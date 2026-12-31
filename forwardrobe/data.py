"""Reproducible, video-disjoint UBC Fashion video sampling."""

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path(os.environ.get("FW_VENDOR", ROOT / "vendor")).resolve()
WEIGHTS = Path(os.environ.get("FW_WEIGHTS", ROOT / "weights")).resolve()
CHECKPOINTS = ROOT / "checkpoints"
RUN = ROOT / "runs/ubc"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def subjects(run, split="all", shard=0, shards=1):
    rows = read_json(run / "manifest.json")["videos"]
    return [r for r in rows if split == "all" or r["split"] == split][shard::shards]


def indices(count, n):
    if count <= n:
        raise ValueError(f"Need at least {n + 1} frames, got {count}")
    return np.rint(np.linspace(1, count - 1, n)).astype(int).tolist()


def frames(row, wanted):
    cap = cv2.VideoCapture(row["path"])
    try:
        for i in range(max(wanted) + 1):
            if not cap.grab():
                raise OSError(f"{row['id']} missing frame {i}")
            if i in wanted:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"{row['id']} frame {i} decode failed")
                yield i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def make_manifest(folder, run, ntrain, ntest, targets, seed, test_list=None):
    if min(ntest, targets) < 1 or ntrain < 0:
        raise ValueError("Require positive test and target counts and nonnegative training count")
    videos = sorted(folder.rglob("*.mp4"))
    files = {p.stem: p for p in videos}
    if len(files) != len(videos):
        raise ValueError("Video IDs must be unique")
    if not files:
        raise FileNotFoundError(folder)
    ids = sorted(files)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if test_list:
        test = [Path(v.strip()).stem for v in test_list.read_text().splitlines() if v.strip()]
        if len(set(test)) != len(test) or not set(test) <= files.keys():
            raise ValueError("Duplicate or unavailable test IDs")
        train = [s for s in ids if s not in set(test)]
    else:
        test, train = ids[:ntest], ids[ntest:]
    if len(train) < ntrain or len(test) < ntest:
        raise ValueError("Not enough subjects for the requested split")
    rows = []
    for split, selected in [("test", test[:ntest]), ("train", train[:ntrain])]:
        for sid in selected:
            cap = cv2.VideoCapture(str(files[sid]))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            row = {
                "id": sid,
                "split": split,
                "path": str(files[sid].resolve()),
                "count": count,
                "fps": fps,
                "ref": 0,
                "targets": indices(count, targets),
            }
            folder_out = run / sid
            folder_out.mkdir(parents=True, exist_ok=True)
            rgb = next(frames(row, {0}))[1]
            Image.fromarray(rgb).save(folder_out / "source.png")
            rows.append(row)
    write_json(
        run / "manifest.json",
        {
            "seed": seed,
            "split_source": str(test_list or "seeded_local"),
            "available_videos": len(files),
            "videos": rows,
        },
    )


def common(parser):
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subject", help="Select one video ID in the split")
    return parser


def selected(args):
    if not 0 <= args.shard < args.shards:
        raise ValueError("Expected 0 <= shard < shards")
    rows = subjects(args.run, args.split, args.shard, args.shards)
    if getattr(args, "subject", None):
        rows = [r for r in rows if r["id"] == args.subject]
        if not rows:
            raise KeyError(args.subject)
    return rows[: args.limit]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, default=ROOT / "data/ubc")
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--train", type=int, default=12)
    p.add_argument("--test", type=int, default=50)
    p.add_argument("--targets", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-list", type=Path, help="One ID per line, in evaluation order")
    args = p.parse_args()
    make_manifest(
        args.videos, args.run, args.train, args.test, args.targets, args.seed, args.test_list
    )
