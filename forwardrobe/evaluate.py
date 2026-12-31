"""Paired LHM, initialization and Forwardrobe evaluation on held-out videos."""

import argparse
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

from .data import common, read_json, selected, write_json
from .inference import bind, coefficients, model, parse_render_args, reference
from .metrics import DETAIL, RGB, detail, metrics
from .render import Posed, load, posed_joints, target
from .residual import pose
from .temporal import sequence


class Scene:
    methods = ("lhm", "init")

    def __init__(self, folder, row, net, driver=None, *, skirt_surface=False):
        self.row, self.folder, self.net = row, folder, net
        self.m = load(driver or folder / "motion.pt")
        self.avatar = bind(folder, self.m, dynamic=net is not None)
        self.m["j3d"] = posed_joints(self.avatar, self.m)
        self.vlm = read_json(folder / "init.json")
        if net is not None:
            self.methods = (*self.methods, "ours")
            self.coeff = coefficients(self.vlm)
        self.layer = None
        if skirt_surface:
            from .skirt import build_surface

            self.methods = (*self.methods, "skirt_surface")
            fps = self.m.get("fps", row.get("fps", 30.0) if driver is None else 30.0)
            self.layer = build_surface(folder, self.avatar, self.m, fps)

    def at(self, t):
        a, m = self.avatar, self.m
        yield "lhm", reference(a, m, t)
        frame = reference(a, m, t, initialized=True)
        yield "init", frame
        if self.net is not None:
            result = self.net.deform(a, m, t)
            frame = Posed(*pose(a, m, t, result, self.coeff), a["cloth"])
            yield "ours", frame
        if "skirt_surface" in self.methods:
            yield "skirt_surface", self.layer(frame, t) if self.layer is not None else frame


def frame_scores(scene, perceptual, size, missing):
    scores = {}
    for t in scene.row["targets"]:
        if t in missing:
            continue
        truth, mask, fg, k = target(scene.folder, scene.m, t, size)
        if mask.sum() < 16:
            missing.append(t)
            continue
        images = [pred.render(k, size) for _, pred in scene.at(t)]
        rgb, sem, alpha = [torch.stack(batch) for batch in zip(*images)]
        quality = metrics(rgb, truth, mask, perceptual)
        diagnostics = detail(rgb, sem, alpha, truth, mask, fg)
        scores[t] = {
            key: dict(zip(RGB + DETAIL, x + y, strict=True))
            for key, x, y in zip(scene.methods, quality, diagnostics, strict=True)
        }
    return scores


def aggregate(records, repeats=10000):
    """Average within each video, then resample paired differences by video."""
    results = {}
    methods = None
    for section in ("rgb", "motion"):
        rows = [r[section] for r in records if r.get(section)]
        if not rows:
            continue
        if methods is None:
            methods = Scene.methods + tuple(k for k in ("ours", "skirt_surface") if k in rows[0])
        if any(set(row) != set(methods) for row in rows):
            raise ValueError("Mixed evaluation modes. Use a separate output for each run.")
        for metric in rows[0]["lhm"]:
            values = np.asarray([[row[k][metric] for k in methods] for row in rows], dtype=float)
            values = values[np.isfinite(values).all(axis=1)]
            if not len(values):
                continue
            stats = {
                "videos": len(values),
                "means": dict(zip(methods, values.mean(0).tolist())),
            }
            for i, base in enumerate(methods[:-1]):
                delta = values[:, -1] - values[:, i]
                rng = np.random.default_rng(26071227)
                sampled = np.concatenate(
                    [
                        rng.choice(delta, size=(min(repeats - b, 256), len(delta))).mean(1)
                        for b in range(0, repeats, 256)
                    ]
                )
                stats[f"vs_{base}"] = {
                    "delta": float(delta.mean()),
                    "ci95": np.quantile(sampled, [0.025, 0.975]).tolist(),
                }
            results.setdefault(section, {})[metric] = stats
    return {
        "attempted": len(records),
        "failed": [r["id"] for r in records if r.get("failure")],
        "scores": results,
    }


@torch.inference_mode()
def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = selected(args)
    if not rows:
        raise ValueError("No videos selected")
    name = "evaluation" if args.dynamic else "evaluation-init"
    dest = args.output or args.run / (name + "-skirt-surface" if args.skirt_surface else name)
    if not args.aggregate:
        net = model(args.checkpoint) if args.dynamic else None
        lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
        for row in rows:
            sid = row["id"]
            folder = args.run / sid
            status = (
                read_json(folder / "status.json")
                if (folder / "status.json").exists()
                else {"success": True}
            )
            path = dest / "videos" / f"{sid}.json"
            if not status["success"]:
                write_json(path, {"id": sid, "failure": status})
                continue
            scene = Scene(folder, row, net, skirt_surface=args.skirt_surface)
            missing = status.get("missing_masks", [])
            scores = frame_scores(scene, lp, args.size, missing)
            record = {
                "id": sid,
                "invalid_masks": missing,
                "targets": scores,
                "missing_poses": scene.m.get("missing", []),
            }
            if args.skirt_surface:
                record["surface_fitted"] = scene.layer is not None
            if scores:
                record["rgb"] = {
                    key: {
                        metric: float(np.mean([v[key][metric] for v in scores.values()]))
                        for metric in RGB + DETAIL
                    }
                    for key in scene.methods
                }
            if args.motion:
                if len(scene.m["indices"]) != row["count"]:
                    raise ValueError("Use a complete motion track for temporal scores")
                report = sequence(scene, args)
                record.update(
                    motion=report["mean"], frames=report["frames"], valid=report["common_valid"]
                )
            write_json(path, record)
            print(sid, len(scores), flush=True)
    if args.shards == 1:
        records = [read_json(dest / "videos" / (row["id"] + ".json")) for row in rows]
        write_json(dest / "summary.json", aggregate(records))
        print(dest / "summary.json")


if __name__ == "__main__":
    p = common(argparse.ArgumentParser(description=__doc__))
    p.set_defaults(split="test")
    p.add_argument("--output", type=Path)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--motion", action="store_true")
    p.add_argument("--flow", action="store_true")
    p.add_argument("--aggregate", action="store_true", help="Summarize completed shards")
    args = parse_render_args(p)
    if args.flow and not args.motion:
        p.error("--flow requires --motion")
    evaluate(args)
