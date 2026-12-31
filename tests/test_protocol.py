import json

import numpy as np
import pytest
import torch

from forwardrobe.data import ROOT
from forwardrobe.evaluate import aggregate
from forwardrobe.metrics import ssim_map
from forwardrobe.temporal import reference_trajectory
from forwardrobe.train import stage_at


def test_protocol():
    def ids(name):
        lines = (ROOT / "configs/splits" / f"{name}.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        assert all(0 < t < r["count"] for r in rows for t in r["targets"])
        result = {r["id"] for r in rows}
        assert len(result) == len(rows)
        return result

    train = ids("train1")
    dev = ids("dev") | ids("penn_dev")
    validation = ids("validation") | ids("penn_val")
    blind = ids("test") | ids("penn_test") | ids("davis") | ids("neuman")
    assert ids("labeler") <= train == ids("train2")
    assert len(train) == 290 and len(blind) == 1353
    assert len(train | dev | validation | blind) == sum(map(len, (train, dev, validation, blind)))


def test_schedule():
    assert [stage_at(i, 50000) for i in [0, 4999, 5000, 39999, 40000, 49999]] == [
        "static",
        "static",
        "dynamic",
        "dynamic",
        "joint",
        "joint",
    ]


def test_video_level_bootstrap():
    result = aggregate(
        [
            {"rgb": {"lhm": {"score": 1.0}, "init": {"score": 2.0}, "ours": {"score": 3.0}}},
            {"id": "failed", "failure": "pose"},
        ],
        repeats=10,
    )
    assert result["failed"] == ["failed"]
    assert result["scores"]["rgb"]["score"]["vs_lhm"]["ci95"] == [2.0, 2.0]


def test_identity_ssim():
    x = torch.rand(3, 3, 20, 20)
    assert ssim_map(x, x).mean().item() == pytest.approx(1.0)


def test_invalid_frames_break_trajectory():
    values = np.zeros((20, 2, 17))
    values[10, 1] = 9999
    valid = np.arange(20) != 10
    results = reference_trajectory(values, valid, 0)
    assert results["velocity_mae"] == results["acceleration_mae"] == 0
    assert results["displacement_15f_mae"] is None


def test_error_decomposition():
    from forwardrobe.metrics import DETAIL, detail

    y = torch.rand(20, 20, 3)
    x = torch.rand(2, 20, 20, 3)
    fg = torch.zeros(20, 20)
    fg[:13, :] = 1
    cloth = fg.clone()
    cloth[:5] = 0
    maps = torch.rand(2, 20, 20)
    values = detail(x, maps, maps, y, cloth, fg)
    for index, row in enumerate(values):
        diagnostics = dict(zip(DETAIL, row, strict=True))
        total = sum(diagnostics[k] for k in ("mse_cloth", "mse_body", "mse_background"))
        assert total == pytest.approx((x[index] - y).square().mean().item(), abs=1e-6)
