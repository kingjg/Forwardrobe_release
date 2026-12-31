"""Bootstrap motion-transfer metrics by source, keeping all five drives together."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from forwardrobe.data import ROOT, read_json


def summarize(folder, bootstrap=10000, *, skirt_surface=False):
    methods = None
    protocol = read_json(ROOT / "configs/transfer.json")
    drives = read_json(ROOT / "configs/cameras.json")
    pairs = []
    for sid, kind in protocol.items():
        for drive in drives:
            row = read_json(folder / drive / f"{sid}.json")
            if (row["id"], row["drive"]) != (sid, drive):
                raise ValueError(f"Invalid transfer record for {sid} and {drive}")
            if methods is None:
                methods = set(row["values"])
                base = "ours" if "ours" in methods else "init"
                method, baseline = ("skirt_surface", base) if skirt_surface else (base, "lhm")
            if set(row["values"]) != methods:
                raise ValueError("Mixed evaluation modes. Use a separate output for each run.")
            for key in (method, baseline):
                if key not in methods:
                    raise ValueError(f"Missing {key} results for {sid} and {drive}")
            pairs.append((sid, kind, drive, row["values"]))
    groups = {
        "skirt": {"long", "regular"},
        "long": {"long"},
        "regular": {"regular"},
        "separate": {"pants", "shorts"},
    }
    for group, categories in groups.items():
        for motion in ["all", *drives]:
            by_metric = defaultdict(lambda: defaultdict(list))
            for sid, kind, drive, values in pairs:
                if kind not in categories or (motion != "all" and motion != drive):
                    continue
                a, b = values[method], values[baseline]
                for key in a.keys() & b.keys():
                    by_metric[key][sid].append([a[key], b[key]])
            for metric, subjects in sorted(by_metric.items()):
                means = np.array([np.mean(v, axis=0) for _, v in sorted(subjects.items())])
                diff = means[:, 0] - means[:, 1]
                rng = np.random.default_rng(26071227)
                sample = rng.choice(diff, size=(bootstrap, len(diff))).mean(1)
                lo, hi = np.quantile(sample, [0.025, 0.975])
                yield {
                    "group": group,
                    "drive": motion,
                    "metric": metric,
                    "n": len(means),
                    method: means[:, 0].mean(),
                    baseline: means[:, 1].mean(),
                    "delta": diff.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--skirt-surface",
        action="store_true",
        help="Compare the skirt surface with the same run without it",
    )
    args = p.parse_args()
    rows = list(summarize(args.folder, skirt_surface=args.skirt_surface))
    name = "summary-skirt-surface.csv" if args.skirt_surface else "summary.csv"
    with (args.folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
