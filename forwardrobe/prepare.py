"""Prepare a video split. Keep failed inputs in the manifest for coverage accounting."""

import argparse
import gc

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from . import label, parsing, pose, reconstruct, vlm
from .data import CHECKPOINTS, WEIGHTS, common, frames, read_json, selected, write_json
from .field import field_grid
from .seam import prepare_asset


def masks(row, folder, parser, dense):
    dst = folder / "frames"
    dst.mkdir(exist_ok=True)
    wanted = {0, *row["targets"]}
    segment, clothes = parser
    missing = []
    images = list(frames(row, wanted))
    for i in range(0, len(images), 6):
        batch = images[i : i + 6]
        labels = parsing.parse(segment, [rgb for _, rgb in batch])
        for (t, rgb), lab in zip(batch, labels, strict=True):
            if np.count_nonzero(lab) < 100 or parsing.garment(lab).sum() < 16:
                missing.append(t)
            Image.fromarray(rgb).save(dst / f"{t}.jpg", quality=98, subsampling=0)
            Image.fromarray(lab).save(dst / f"{t}.png")
    if 0 in missing:
        raise ValueError("Missing source segmentation")
    if dense:
        output, batch = [], []
        for t, rgb in frames(row, set(range(row["count"]))):
            batch.append(rgb)
            if len(batch) == 16 or t + 1 == row["count"]:
                output.append(label.reference_labels(clothes, batch))
                batch.clear()
        labels = np.concatenate(output)
        np.savez_compressed(folder / "labels.npz", labels=labels)
        ref = labels[0]
    else:
        ref = label.reference_labels(clothes, [images[0][1]])[0]
    Image.fromarray(ref).save(folder / "ref_labels.png")
    return missing


@torch.no_grad()
def prepare(args):
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    rows = selected(args)
    if not rows:
        return
    if not args.labeler_only:
        vlm.classify(args)
        gc.collect()
        torch.cuda.empty_cache()
    hmr = pose.estimator()
    dino, parser = label.encoders()
    backbone = reconstruct.backbone()
    if not args.labeler_only:
        net = label.Labeler().cuda().eval()
        net.load_state_dict(load_file(args.checkpoint))
        field = field_grid()
    for row in rows:
        folder = args.run / row["id"]
        path = folder / "status.json"
        if path.exists() and not args.force:
            state = read_json(path)
            if (
                state["success"]
                and state["preset"] == args.preset
                and state["dense"] == args.dense
                and state["labeler_only"] == args.labeler_only
            ):
                continue
        state = {
            "id": row["id"],
            "success": False,
            "preset": args.preset,
            "dense": args.dense,
            "labeler_only": args.labeler_only,
        }
        try:
            state["step"] = "pose"
            pose.estimate(row, hmr, args)
            state["step"] = "segmentation"
            state["missing_masks"] = masks(row, folder, parser, args.dense)
            state["step"] = "reconstruction"
            reconstruct.export(backbone, folder)
            if not args.labeler_only:
                state["step"] = "garment"
                data = label.prepare(folder, dino, parser, 512)
                label.save_labels(folder, net, data)
                state["step"] = "seam"
                prepare_asset(folder, field, args.preset)
            state.update(success=True, step="done")
        except (ValueError, IndexError) as error:
            state["error"] = str(error)
        write_json(path, state)
        print(row["id"], state["step"], state.get("error", ""), flush=True)


if __name__ == "__main__":
    p = common(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--preset", choices=("spread", "inference"), default="inference")
    p.add_argument("--dense", action="store_true", help="Compute evaluation masks for every frame")
    p.add_argument(
        "--labeler-only", action="store_true", help="Stop after reconstruction for labeler training"
    )
    p.add_argument("--checkpoint", type=str, default=CHECKPOINTS / "labeler.safetensors")
    p.add_argument("--force", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.set_defaults(model=WEIGHTS / "Qwen2-VL-7B-Instruct", full=True)
    args = p.parse_args()
    if args.labeler_only:
        args.full = False
    prepare(args)
