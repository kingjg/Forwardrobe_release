"""Convert one of LHM's numbered smplx_params directories to a dense motion track."""

import argparse
from pathlib import Path

import torch

from forwardrobe.data import read_json


def convert(folder):
    files = sorted(folder.glob("*.json"), key=lambda x: int(x.stem))
    if not files:
        raise FileNotFoundError(folder)
    numbers = [int(file.stem) for file in files]
    if numbers != list(range(numbers[0], numbers[0] + len(files))):
        raise ValueError("Missing SMPL-X frames")
    parts = {
        "root_pose": 1,
        "body_pose": 21,
        "jaw_pose": 1,
        "leye_pose": 1,
        "reye_pose": 1,
        "lhand_pose": 15,
        "rhand_pose": 15,
    }
    poses, translations, cameras = [], [], []
    for file in files:
        row = read_json(file)
        if not {"body_pose", "root_pose", "trans", "focal", "princpt"} <= row.keys():
            raise ValueError(f"Incomplete frame {file}")
        poses.append(
            torch.cat(
                [
                    torch.as_tensor(row[k], dtype=torch.float32).reshape(n, 3)
                    if k in row
                    else torch.zeros(n, 3)
                    for k, n in parts.items()
                ]
            )
        )
        translations.append(row["trans"])
        fx, fy = torch.tensor(row["focal"]).flatten().tolist()
        x, y = torch.tensor(row["princpt"]).flatten().tolist()
        cameras.append([[fx, 0, x], [0, fy, y], [0, 0, 1]])
    m = {
        "pose": torch.stack(poses),
        "trans": torch.tensor(translations).float().reshape(-1, 3),
        "K": torch.tensor(cameras).float(),
        "count": len(files),
        "indices": list(range(len(files))),
        "original_indices": numbers,
        "fps": 30.0,
    }
    if not all(torch.isfinite(v).all() for v in m.values() if torch.is_tensor(v)):
        raise ValueError("Non-finite parameters")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(convert(args.input), args.output)
