"""Train the garment adapter using static, dynamic and joint optimization."""

import argparse
import math
import random
from functools import lru_cache
from pathlib import Path

import cv2
import torch
from safetensors.torch import load_file, save_file

from .data import ROOT, read_json, subjects, write_json
from .dynamic import Forwardrobe, baseline, scene
from .losses import Objective
from .render import target


def stage_at(step, steps):
    if step < max(1, steps // 10):
        return "static"
    return "dynamic" if step < max(2, steps * 4 // 5) else "joint"


def sample_video(rng, fashion, actions, fashion_fraction):
    if not actions or (fashion and rng.random() < fashion_fraction):
        return rng.choice(fashion)
    return rng.choice(actions[rng.choice(sorted(actions))])


def train(args):
    cfg = read_json(args.config)["stages"][args.phase - 1]
    if args.steps:
        cfg["steps"] = args.steps
    n, batch = cfg["steps"], cfg["batch"]
    if n < (3 if args.phase == 1 else 1) or batch < 1:
        raise ValueError("The first phase needs three stages and a positive batch size")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    rng = random.Random(cfg["seed"])
    rows = subjects(args.run, "train")
    data = {r["id"]: r for r in rows}
    if (
        not rows
        or len(rows) != len(data)
        or data.keys() & {r["id"] for r in subjects(args.run, "test")}
    ):
        raise ValueError("Training IDs must be unique, nonempty and disjoint from test IDs")
    fashion, actions = [], {}
    for sid, row in data.items():
        if row.get("action"):
            actions.setdefault(row["action"], []).append(sid)
        else:
            fashion.append(sid)
        info = read_json(args.run / sid / "init.json")
        if info.get("preset") != cfg["seam"]:
            raise ValueError(f"Expected {cfg['seam']} seam initialization for {sid}")
    net = Forwardrobe().cuda().train()
    if args.initial:
        net.load_state_dict(load_file(args.initial))
    loss_fn = Objective(cfg["loss"]).cuda()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=0.0001, fused=True
    )
    args.output.mkdir(parents=True, exist_ok=True)
    resume = args.output / "resume.pt"
    recipe = {"parameters": cfg, "phase": args.phase, "train": list(data), "size": args.size}
    start = 0
    if args.resume:
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if state["recipe"] != recipe:
            raise ValueError("Resume parameters or training IDs changed")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        start = state["step"]
        del state
    elif (args.output / "recipe.json").exists():
        raise FileExistsError("Use an empty output directory or --resume")
    write_json(args.output / "recipe.json", recipe)

    @lru_cache(maxsize=args.avatars)
    def asset(sid):
        return scene(args.run / sid)

    @lru_cache(maxsize=args.cache)
    def sample(sid, t):
        a, m = asset(sid)
        rgb, mask, fg, k = target(args.run / sid, m, t, args.size)
        anchor = baseline(a, m, t, k, args.size, initialized=True)
        return (
            k,
            rgb[None].permute(0, 3, 1, 2),
            mask[None, None],
            fg[None, None],
            anchor[None].permute(0, 3, 1, 2),
        )

    previous = None
    for step in range(start, n):
        stage = stage_at(step, n) if args.phase == 1 else "joint"
        if stage != previous:
            net.stage(stage)
            previous = stage
        factor = 0.25 if stage == "joint" else 1.0
        if args.phase == 2:
            factor = 0.25 + 0.375 * (1 + math.cos(math.pi * step / n))
        for group in optimizer.param_groups:
            group["lr"] = cfg["lr"] * factor
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(batch):
            sid = sample_video(rng, fashion, actions, cfg["fashion_fraction"])
            t = rng.choice(data[sid]["targets"])
            a, m = asset(sid)
            k, *truth = sample(sid, t)
            out = net(a, m, t, k, args.size, stage=stage, temporal=True)
            value, _ = loss_fn(out, *truth)
            (value / batch).backward()
            total = total + value.detach() / batch
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == n:
            print(
                f"{stage} {step + 1}/{n}  loss {float(total):.6f}  grad {float(norm):.4f}",
                flush=True,
            )
        if (step + 1) % 500 == 0 or step + 1 == n:
            state = {
                "recipe": recipe,
                "step": step + 1,
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": rng.getstate(),
            }
            tmp = resume.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(resume)
            save_file(net.state_dict(), args.output / "dynamic.safetensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    p.add_argument("--phase", type=int, choices=(1, 2), default=1)
    p.add_argument("--initial", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--avatars", type=int, default=32)
    p.add_argument("--cache", type=int, default=256)
    args = p.parse_args()
    if args.phase == 2 and not (args.initial or args.resume):
        p.error("Provide the first phase checkpoint with --initial")
    train(args)
