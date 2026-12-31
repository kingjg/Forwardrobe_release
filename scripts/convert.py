"""Build predeclared person tracks for cross-dataset evaluation with a shared input crop."""

import argparse
import io
import random
import re
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from forwardrobe.data import ROOT

DATA = ROOT / "data/robust"
CACHE = ROOT / "data/tracks"

NEUMAN = ["bike", "citron", "jogging", "lab", "parkinglot", "seattle"]
# Per-video DAVIS person instance numbers selected from annotation 00000 only.
DAVIS = {
    "bike-packing": 2,
    "bmx-bumps": 1,
    "bmx-trees": 1,
    "boxing-fisheye": 3,
    "breakdance": 1,
    "breakdance-flare": 1,
    "crossing": 2,
    "dance-jump": 1,
    "dance-twirl": 1,
    "dancing": 1,
    "hike": 1,
    "hockey": 1,
    "horsejump-high": 2,
    "horsejump-low": 2,
    "india": 2,
    "judo": 2,
    "kite-surf": 1,
    "kite-walk": 2,
    "lab-coat": 4,
    "lady-running": 1,
    "lindy-hop": 1,
    "loading": 2,
    "longboard": 1,
    "lucia": 1,
    "paragliding-launch": 1,
    "parkour": 1,
    "rollerblade": 1,
    "skate-park": 1,
    "snowboard": 2,
    "swing": 1,
    "tennis": 1,
}
SIDE = 512


def penn_rows():
    import pyarrow.parquet as pq

    rng = random.Random(2026122607)
    records = {}
    for split in ("train", "test"):
        sequences = pq.read_table(DATA / "penn" / f"{split}.parquet").to_pylist()
        for act in sorted({x["action"] for x in sequences}):
            rows = sorted(
                (x for x in sequences if x["action"] == act), key=lambda x: x["sequence_id"]
            )
            if split == "train":
                rng.shuffle(rows)
                groups = {"penn_dev": rows[:10], "penn_val": rows[10:14], "penn_fit": rows[14:30]}
            else:
                groups = {"penn_test": rows}
            for group, values in groups.items():
                for row in values:
                    sid = row["sequence_id"]
                    assert sid not in records and row["num_frames"] > 10
                    records[sid] = {
                        "group": group,
                        "id": "penn_" + sid,
                        "action": act,
                        "view": row["view"],
                        "count": row["num_frames"],
                        "original_split": split,
                        "bbox": row["bbox"],
                        "items": [],
                    }
    assert len(records) == 1518
    return records


@lru_cache(maxsize=8)
def opened(path):
    return zipfile.ZipFile(path) if path.endswith(".zip") else open(path, "rb")


def uncompress(raw):
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("frame decode")
    return arr


def frame_stream(job):
    if "items" in job:
        prev = None
        for (path, off, size), bbox in zip(job["items"], job["bbox"], strict=True):
            stream = opened(path)
            stream.seek(off)
            frame = uncompress(stream.read(size))
            if (
                bbox is None
                or not np.isfinite(bbox).all()
                or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 5
            ):
                bbox = prev if prev is not None else [0, 0, frame.shape[1], frame.shape[0]]
            prev = bbox
            yield frame, bbox
        return
    clip = opened(str(DATA / (job["group"] + ".zip")))
    previous = None
    for key, mask in job["pairs"]:
        im = uncompress(clip.read(key))
        label = np.asarray(Image.open(io.BytesIO(clip.read(mask))))
        selected = label == job["instance"]
        im[~selected] = 255
        y, x = np.where(selected)
        if len(x) > 32:
            previous = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
        yield im, previous or [0, 0, im.shape[1], im.shape[0]]


def build(job):
    cv2.setNumThreads(1)
    sid = job["id"]
    folder = CACHE
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (sid + ".mkv")
    n = job["count"]
    if not output.is_file():
        tmp = folder / (sid + ".partial.mkv")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 30, (SIDE, SIDE))
        if not writer.isOpened():
            raise RuntimeError("FFV1 required")
        for i, (rgb, (x0, y0, x1, y1)) in enumerate(frame_stream(job)):
            scale = SIDE / max(1.40 * max(x1 - x0 + 1, y1 - y0 + 1), 32)
            M = np.array(
                [
                    [scale, 0, (SIDE - scale * (x0 + x1)) / 2],
                    [0, scale, (SIDE - scale * (y0 + y1)) / 2],
                ],
                np.float32,
            )
            crop = cv2.warpAffine(
                rgb, M, (SIDE, SIDE), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR
            )
            writer.write(crop)
        writer.release()
        assert i + 1 == n, (sid, i + 1, n)
        tmp.replace(output)
    print(sid, flush=True)


def main(workers, datasets):
    penn = penn_rows() if "penn" in datasets else {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("train", "test") if "penn" in datasets else ():
            for path in sorted((DATA / "penn").glob(split + "-*.tar")):
                with tarfile.open(path, "r:") as arc:
                    for f in arc:
                        sid, _, file = f.name.partition("/")
                        if sid in penn and file.endswith(".jpg"):
                            r = penn[sid]
                            assert r["original_split"] == split
                            r["items"].append(
                                (str(path), f.offset_data, f.size, int(Path(file).stem))
                            )
            for x in penn.values():
                if x["original_split"] != split:
                    continue
                items = sorted(x["items"], key=lambda x: x[3])
                assert len(items) == x["count"], (x["id"], len(items), x["count"])
                x["items"] = [i[:3] for i in items]
            if split == "train":
                for group in ("penn_dev", "penn_val", "penn_fit"):
                    list(pool.map(build, [x for x in penn.values() if x["group"] == group]))
            else:
                list(pool.map(build, [x for x in penn.values() if x["group"] == "penn_test"]))
        for group, names in [("neuman", NEUMAN), ("davis", list(DAVIS))]:
            if group not in datasets:
                continue
            jobs = []
            with zipfile.ZipFile(DATA / (group + ".zip")) as pack:
                for name in names:
                    im = (
                        f"dataset/{name}/images/"
                        if group == "neuman"
                        else f"DAVIS/JPEGImages/480p/{name}/"
                    )
                    seg = im.replace("/images/", "/segmentations/").replace(
                        "/JPEGImages/", "/Annotations/"
                    )
                    pairs = sorted(
                        (f, seg + Path(f).stem + ".png")
                        for f in pack.namelist()
                        if f.startswith(im) and re.fullmatch(r"\d+\.(?:jpg|png)", Path(f).name)
                    )
                    assert len(pairs) > 10 and all(m in pack.NameToInfo for _, m in pairs)
                    jobs.append(
                        {
                            "group": group,
                            "id": group + "_" + name,
                            "count": len(pairs),
                            "pairs": pairs,
                            "instance": 255 if group == "neuman" else DAVIS[name],
                        }
                    )
            list(pool.map(build, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("datasets", choices=["penn", "neuman", "davis"], nargs="+")
    args = p.parse_args()
    main(args.workers, args.datasets)
