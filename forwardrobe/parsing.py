"""Sapiens2 supervision. Keep discrete labels in the camera of each original frame."""

import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import VENDOR, WEIGHTS, common, frames, selected


def parser_model():
    from sapiens.dense.models import init_model

    config = (
        VENDOR
        / "sapiens2/sapiens/dense/configs/seg/shutterstock_goliath/sapiens2_0.4b_seg_shutterstock_goliath-1024x768.py"
    )
    return init_model(config, WEIGHTS / "sapiens2-seg-0.4b/sapiens2_0.4b_seg.safetensors")


@torch.inference_mode()
def parse(model, images):
    # RGB, preserve aspect ratio. Remove letterbox padding before interpolation.
    h, w = images[0].shape[:2]
    ratio = min(1024 / h, 768 / w)
    sh, sw = round(h * ratio), round(w * ratio)
    top, left = (1024 - sh) // 2, (768 - sw) // 2
    x = torch.as_tensor(np.stack(images), device="cuda").permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, (sh, sw), mode="bilinear", align_corners=False)
    x = F.pad(x, (left, 768 - sw - left, top, 1024 - sh - top), value=1.0)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(x)
    y = F.interpolate(y.float(), (1024, 768), mode="bilinear", align_corners=False)
    y = F.interpolate(
        y[:, :, top : top + sh, left : left + sw], (h, w), mode="bilinear", align_corners=False
    )
    return y.argmax(1).byte().cpu().numpy()


def garment(labels):
    return (labels == 13) | (labels == 23)


if __name__ == "__main__":
    args = common(argparse.ArgumentParser()).parse_args()
    cv2.setNumThreads(1)
    model = parser_model()
    for row in selected(args):
        path = args.run / row["id"] / "frames"
        path.mkdir(exist_ok=True)
        idx = [i for i in [row["ref"], *row["targets"]] if not (path / f"{i}.png").exists()]
        if not idx:
            continue
        batch = list(frames(row, set(idx)))
        for offset in range(0, len(batch), 6):
            part = batch[offset : offset + 6]
            labels = parse(model, [v for _, v in part])
            for (i, rgb), lab in zip(part, labels):
                if not np.any(lab):
                    raise ValueError(f"No foreground detected in {row['id']} frame {i}")
                Image.fromarray(rgb).save(path / f"{i}.jpg", quality=98, subsampling=0)
                Image.fromarray(lab).save(path / f"{i}.png")
        print(row["id"], len(batch), flush=True)
