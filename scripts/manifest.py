"""Resolve the published clip lists against local copies of the videos."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from forwardrobe.data import ROOT, frames, write_json


def main():
    folder = ROOT / "configs/splits"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=sorted(x.stem for x in folder.glob("*.jsonl")))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--videos", type=Path, default=ROOT / "data")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if (args.run / "manifest.json").exists():
        p.error("Run already has a manifest")
    lookup = {}
    for video in args.videos.rglob("*"):
        if video.suffix.lower() not in (".mp4", ".mkv"):
            continue
        lookup.setdefault(video.stem, []).append(video.resolve())
    rows = []
    lines = (folder / (args.split + ".jsonl")).read_text().splitlines()
    for line in lines[: args.limit]:
        row = json.loads(line)
        sid = row["id"]
        matches = lookup.get(sid, [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected one video named {sid} under {args.videos}, found {len(matches)}"
            )
        path = str(matches[0])
        cap = cv2.VideoCapture(path)
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if count != row["count"]:
            raise ValueError(f"Frame count mismatch for {sid}")
        split = "train" if args.split in ("labeler", "train1", "train2") else "test"
        row.update(path=path, ref=0, split=split, fps=fps)
        dest = args.run / sid
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(next(frames(row, {0}))[1]).save(dest / "source.png")
        rows.append(row)
    write_json(args.run / "manifest.json", {"split": args.split, "videos": rows})
    print(f"Wrote {len(rows)} entries to {args.run}")


if __name__ == "__main__":
    main()
