import argparse
import sys

import pytest

from forwardrobe import inference
from forwardrobe.evaluate import aggregate
from scripts import transfer_stats


@pytest.mark.parametrize(
    "flags", [[], ["--no-dynamic"], ["--no-dynamic", "--skirt-surface"], ["--skirt-surface"]]
)
def test_motion_network_is_opt_in(flags, monkeypatch, tmp_path):
    (tmp_path / "dynamic.safetensors").touch()
    monkeypatch.setattr(inference, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["forwardrobe", *flags])
    args = inference.parse_render_args(argparse.ArgumentParser())
    assert not args.dynamic and args.checkpoint is None
    assert args.skirt_surface == ("--skirt-surface" in flags)


def test_missing_motion_weights_fail_before_reconstruction(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(inference, "CHECKPOINTS", tmp_path)
    path = tmp_path / "result.mp4"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "forwardrobe",
            "--image",
            "person.png",
            "--motion",
            "drive.mp4",
            "--output",
            str(path),
            "--dynamic",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        inference.main()
    assert exc.value.code == 2
    assert "--no-dynamic" in capsys.readouterr().err
    assert not path.with_suffix(".work").exists()


def test_motion_checkpoint_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "CHECKPOINTS", tmp_path)
    default = tmp_path / "dynamic.safetensors"
    custom = tmp_path / "mine.safetensors"
    default.touch()
    custom.touch()
    for flags, path in [
        (["--dynamic"], default),
        (["--checkpoint", str(custom)], custom),
        (["--dynamic", "--checkpoint", str(custom)], custom),
    ]:
        monkeypatch.setattr(sys, "argv", ["forwardrobe", *flags])
        args = inference.parse_render_args(argparse.ArgumentParser())
        assert args.dynamic and args.checkpoint == path
    monkeypatch.setattr(sys, "argv", ["forwardrobe", "--no-dynamic", "--checkpoint", str(custom)])
    with pytest.raises(SystemExit):
        inference.parse_render_args(argparse.ArgumentParser())


def test_no_dynamic_evaluation():
    scores = {"lhm": {"psnr": 21.0}, "init": {"psnr": 22.0}}
    base = aggregate([{"rgb": scores}], repeats=5)["scores"]["rgb"]["psnr"]
    assert base["vs_lhm"]["delta"] == 1
    combined = dict(scores, skirt_surface={"psnr": 22.5})
    fit = aggregate([{"rgb": combined}], repeats=5)["scores"]["rgb"]["psnr"]
    assert fit["vs_init"]["delta"] == 0.5
    assert "ours" not in fit["means"]
    with pytest.raises(ValueError, match="Mixed evaluation"):
        aggregate([{"rgb": scores}, {"rgb": dict(scores, ours={"psnr": 21.9})}], repeats=5)


@pytest.mark.parametrize("skirt_surface,base", [(False, "lhm"), (True, "init")])
def test_no_dynamic_transfer_summary(tmp_path, monkeypatch, skirt_surface, base):
    def load(path):
        if path.name == "transfer.json":
            return {"a": "long"}
        if path.name == "cameras.json":
            return {"walk": {}}
        values = {"lhm": {"gap": 0.3}, "init": {"gap": 0.2}, "skirt_surface": {"gap": 0.1}}
        return {"id": "a", "drive": "walk", "values": values}

    monkeypatch.setattr(transfer_stats, "read_json", load)
    row = next(transfer_stats.summarize(tmp_path, bootstrap=10, skirt_surface=skirt_surface))
    assert base in row and "ours" not in row
    assert row["delta"] == pytest.approx(-0.1)
