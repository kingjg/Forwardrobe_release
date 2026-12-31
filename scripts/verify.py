"""Verify the bundled garment labeler without importing PyTorch."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    meta = json.loads((root / "configs/checkpoints.json").read_text())
    for name, info in meta.items():
        path = root / "checkpoints" / name
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != info["sha256"] or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Invalid checkpoint {name}")
        print(f"{name} OK")


if __name__ == "__main__":
    main()
