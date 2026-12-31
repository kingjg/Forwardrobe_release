"""Download and verify the upstream models used in the experiments."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("FW_WEIGHTS", ROOT / "weights"))
VENDOR = Path(os.environ.get("FW_VENDOR", ROOT / "vendor"))


def verify(path, meta):
    if path.stat().st_size != meta["bytes"]:
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")


def fetch(item):
    name, meta = item
    if name == "vgg16":
        import torch

        path = Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
    else:
        path = WEIGHTS / Path(name).relative_to("weights")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        partial = path.with_name(path.name + ".partial")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", str(partial), meta["url"]],
            check=True,
        )
        verify(partial, meta)
        partial.replace(path)
    else:
        verify(path, meta)
    print(f"Verified {path.name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--no-vlm", action="store_true", help="Use a manual garment profile")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without downloading or unpacking",
    )
    args = p.parse_args()
    lhm = VENDOR / "LHM"
    if not (lhm / "LHM").is_dir():
        p.error("Install the LHM dependency with scripts/setup.sh first")
    entries = json.loads((ROOT / "configs/pretrained.json").read_text())
    if args.no_vlm:
        entries = {k: v for k, v in entries.items() if "Qwen2-VL" not in k}
    if args.check_only:
        import torch

        for name, meta in entries.items():
            path = (
                Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
                if name == "vgg16"
                else WEIGHTS / Path(name).relative_to("weights")
            )
            verify(path, meta)
        print(f"Verified {len(entries)} files")
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(fetch, entries.items()))
    required = [
        "human_model_files/pose_estimate/multiHMR_896_L.pt",
        "dense_sample_points",
        "voxel_grid/voxel_192.pth",
    ]
    if not all((lhm / "pretrained_models" / name).exists() for name in required):
        with tarfile.open(WEIGHTS / "LHM_prior_model.tar") as archive:
            archive.extractall(lhm, filter="data")
    for name in required:
        if not (lhm / "pretrained_models" / name).exists():
            raise FileNotFoundError(name)


if __name__ == "__main__":
    main()
