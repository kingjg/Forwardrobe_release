import json
import sys

import numpy as np
import pytest
import torch

from forwardrobe import inference
from forwardrobe.data import ROOT, read_json
from forwardrobe.evaluate import aggregate
from forwardrobe.skirt import build_surface
from forwardrobe.skirt.adaptive import strain_signal
from forwardrobe.skirt.elastic import spring_response
from forwardrobe.skirt.fabric import fabric_covariance
from forwardrobe.skirt.pattern import InsufficientMaterial, clean_bounds
from forwardrobe.skirt.tailoring import relative_extension, schedule


@pytest.mark.parametrize(
    "flag, fitted", [(None, False), ("--no-skirt-surface", False), ("--skirt-surface", True)]
)
def test_cli_switch(tmp_path, monkeypatch, flag, fitted):
    seen = []
    args = [
        "forwardrobe",
        "--subject",
        str(tmp_path),
        "--motion",
        "pose.pt",
        "--output",
        str(tmp_path / "clip.mp4"),
    ]
    if flag:
        args.append(flag)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(inference, "motion", lambda args: (None, None, 30.0))
    monkeypatch.setattr(inference, "animate", lambda args, *_: seen.append(args.skirt_surface))
    inference.main()
    assert seen == [fitted]


def test_separate_legs_skip_surface_before_reading_reference(tmp_path):
    (tmp_path / "init.json").write_text(json.dumps({"use_seam_close": False}))
    assert build_surface(tmp_path, {}, {}, 30.0) is None


def test_too_few_garment_points(tmp_path):
    (tmp_path / "init.json").write_text(json.dumps({"use_seam_close": True}))
    a = {
        "cloth": torch.ones(60, dtype=torch.bool),
        "protected": torch.arange(60) >= 49,
        "opacity": torch.ones(60, 1),
    }
    assert build_surface(tmp_path, a, {}, 30.0) is None
    with pytest.raises(ValueError):
        build_surface(tmp_path, a, {}, 0.0)
    with pytest.raises(InsufficientMaterial):
        clean_bounds(np.zeros((64, 64), dtype=bool), 0.0, 45.0)


def test_periodic_covariance():
    angle = torch.arange(96) * (2 * torch.pi / 96)
    y = torch.linspace(0, 0.45, 60)[:, None].expand(-1, len(angle))
    cylinder = torch.stack(
        (0.22 * torch.sin(angle).expand_as(y), y, 0.22 * torch.cos(angle).expand_as(y)), -1
    )
    cov, normals = fabric_covariance(cylinder, 0.7, 0.001)
    assert torch.linalg.eigvalsh(cov).amin() > 0
    assert (normals[:, 0] * normals[:, -1]).sum(-1).amin() > 0.99
    shifted, _ = fabric_covariance(cylinder.roll(6, 1), 0.7, 0.001)
    torch.testing.assert_close(shifted.reshape(60, 96, 3, 3), cov.reshape(60, 96, 3, 3).roll(6, 1))


def test_static_and_stretched_legs():
    options = read_json(ROOT / "configs/skirt.json")
    rails = torch.zeros(32, 12, 2, 3)
    rails[:, :, 1, 0] = 0.24
    rest = rails[0].clone()
    assert relative_extension(rails, rest, 0.5) == 0
    rails[16:, :, 1, 0] += 0.45
    assert float(relative_extension(rails, rest, 0.5)) == pytest.approx(0.45)
    for amount in (0.0, 0.5, 1.0):
        cfg = schedule(options, amount)
        assert type(cfg.hold) is int and type(cfg.iterations) is int
        static = strain_signal(rails[:1], torch.full((12,), 0.12), 0.5, 30.0, cfg)
        assert torch.equal(static, torch.zeros_like(static))
        active = strain_signal(rails, torch.full((12,), 0.12), 0.5, 30.0, cfg)
        assert (0 <= active).all() and (active <= 1.0).all() and active[-1] > 0.99


def test_bounded_response():
    target = torch.zeros(80, 6, 3)
    target[16:, :, 0] = 2.0
    for n in [1, 2, 10, 80]:
        x = spring_response(target[:n], 30.0, 2.46, 0.66, 0.045)
        assert torch.isfinite(x).all()
        assert x.norm(dim=-1).max() <= 0.045001
        if n < 16:
            assert torch.count_nonzero(x) == 0


def test_paired_baselines():
    row = {
        "rgb": {
            k: {"score": float(i)} for i, k in enumerate(("lhm", "init", "ours", "skirt_surface"))
        }
    }
    stats = aggregate([row], repeats=10)["scores"]["rgb"]["score"]
    assert stats["vs_ours"]["delta"] == 1.0
    assert stats["vs_lhm"]["delta"] == 3.0
    other = {"rgb": {k: v for k, v in row["rgb"].items() if k != "skirt_surface"}}
    with pytest.raises(ValueError, match="Mixed evaluation"):
        aggregate([row, other], repeats=10)


def test_ring_filter_wraps_without_shrinking_centroid():
    from forwardrobe.skirt.hem import smooth_rings

    x = torch.zeros(3, 128, 3)
    x[0, 0, 0] = 1.0
    y = smooth_rings(x, 4)
    assert 0.0 < y[0, -1, 0] < y[0, 0, 0] < 1.0
    torch.testing.assert_close(y.sum(1), x.sum(1))
    torch.testing.assert_close(y.roll(19, 1), smooth_rings(x.roll(19, 1), 4))


def test_opening_interpolates_both_panels():
    from forwardrobe.skirt.hem import opening_at

    angle = torch.arange(128) * (2 * torch.pi / 128)
    u = torch.sin(angle)
    ring = torch.stack((0.4 * u, 1.0 - 0.08 * u, 0.13 * torch.cos(angle)), 1)
    x = torch.tensor([-0.17, 0.0, 0.24])
    expected = torch.stack((x, 1.0 - 0.2 * x, torch.zeros(3)), 1)
    # Displace each point perpendicular to the line joining the two corners.
    points = expected + torch.tensor([[-0.008, -0.04, 0.2], [0.06, 0.30, -0.1], [-0.08, -0.4, 0.3]])
    torch.testing.assert_close(opening_at(ring, points), expected, atol=1e-4, rtol=0)
    collapsed = torch.zeros_like(ring)
    assert torch.isfinite(opening_at(collapsed, points)).all()


def test_fringe_respects_footwear_and_layered_clothing():
    from types import SimpleNamespace

    from forwardrobe.skirt.hem import fringe_weights

    n = 6
    joints = torch.zeros(12, 3)
    joints[[1, 2], 1] = -0.06
    joints[[4, 5], 1] = -0.42
    joints[[7, 8], 1] = -0.85
    skin = torch.zeros(n, 12)
    skin[:, 4] = 1.0
    skin[1, 4], skin[1, 7] = 0.9, 0.1
    a = {
        "init": {},
        "skinning_weights": skin,
        "cloth": torch.ones(n, dtype=torch.bool),
        "protected": torch.ones(n, dtype=torch.bool),
        "membership": torch.ones(n, 1),
        "joints": joints,
    }
    a["cloth"][2], a["protected"][3] = False, False
    x = torch.tensor([[0.09, -0.50, 0.0]]).repeat(n, 1)
    x[4, 0] = 0.0
    phase = torch.ones(n)
    phase[5] = 0.5
    model = SimpleNamespace(
        a=a, x0=x, relative_height=phase, c=SimpleNamespace(length=0.5, registration=None)
    )
    torch.testing.assert_close(fringe_weights(model), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    a["init"]["outer_hem"] = -0.5
    assert torch.count_nonzero(fringe_weights(model)) == 0


def test_rim_measurement_requires_visible_fabric():
    from forwardrobe.rim import RimProbe

    body = torch.zeros(12, 3)
    body[[1, 2], 1] = -0.06
    body[[4, 5], 1] = -0.45
    body[[7, 8], 1] = -0.92
    pose = body[None].clone()
    pose[..., 2] += 3.0
    camera = torch.tensor([[750.0, 0.0, 256.0], [0.0, 750.0, 256.0], [0.0, 0.0, 1.0]])
    probe = RimProbe({"joints": body}, pose, 0.48, camera, 512)
    assert probe.grid(0).shape == (1, 384, 192, 2)
    clean = torch.zeros(2, 384, 192)
    clean[:, 65:131, 60:114] = 1.0
    hand = clean.clone()
    hand[0, 94:97, 114:140] = 1.0
    garment = hand.clone()
    garment[1] = garment[0]
    rows = probe.measure([clean, hand, garment])
    assert rows[:, 1].tolist() == [0.0, 1.0, 1.0]
    assert rows[:, 3].tolist() == [0.0, 0.0, 1.0]


def test_ankle_support_requires_a_visible_skirt_label(monkeypatch):
    from types import SimpleNamespace

    from forwardrobe.skirt import hem

    # Only the first two samples project onto annotated skirt or dress pixels.
    uv = torch.tensor(
        [[0, 0, 1], [1, 0, 1], [2, 0, 1], [-1, 0, 1], [1, 0, -1], [0, 1, 1]], dtype=torch.float32
    )
    monkeypatch.setattr(hem, "lbs", lambda *args: (uv, None))
    n = len(uv)
    joints = torch.zeros(12, 3)
    joints[[1, 2], 1] = -0.06
    joints[[4, 5], 1] = -0.42
    joints[[7, 8], 1] = -0.85
    skin = torch.zeros(n, 12)
    skin[:, 4], skin[:, 7] = 0.35, 0.65
    a = {
        "init": {},
        "skinning_weights": skin,
        "cloth": torch.ones(n, dtype=torch.bool),
        "protected": torch.ones(n, dtype=torch.bool),
        "membership": torch.ones(n, 1),
        "joints": joints,
        "query_points": uv,
        "offset_xyz": torch.zeros_like(uv),
        "rotation": None,
    }
    reg = {"source": {"matrices": [None], "trans": [None]}, "labels": torch.tensor([[5, 7, 9]])}
    m = SimpleNamespace(
        a=a,
        x0=torch.tensor([[0.09, -0.8, 0.0]]).repeat(n, 1),
        relative_height=torch.ones(n),
        c=SimpleNamespace(length=0.8, registration=reg, camera=torch.eye(3)),
    )
    torch.testing.assert_close(hem.fringe_weights(m), torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))


def test_raised_leg_support_is_local_and_continuous():
    from types import SimpleNamespace

    from forwardrobe.skirt.hem import HemOptions, LegContact

    o = HemOptions(**read_json(ROOT / "configs/skirt.json")["hem"])
    t, n, r = 19, 96, 55
    height = torch.linspace(0.0, 1.0, r)
    rails = torch.zeros(t, r, 2, 3)
    rails[:, :, 0, 1] = height * 0.9
    rails[:, :, 1, 0] = height * 0.9
    rails[:, :, 1, 1] = height * torch.linspace(-0.12, -0.06, t)[:, None]
    model = SimpleNamespace(
        rails=rails,
        signal=torch.ones(t),
        d=height,
        track={"fps": 30.0},
        opts=SimpleNamespace(pitch=0.015),
        c=SimpleNamespace(length=0.9, ux=torch.arange(n)),
    )
    edge = SimpleNamespace(
        options=o,
        down=torch.tensor([[0.0, 1.0, 0.0]]).repeat(t, 1),
        front=torch.tensor([[0.0, 0.0, 1.0]]).repeat(t, 1),
    )
    contact = LegContact(model, torch.ones(t), torch.zeros(t), o)
    paired = LegContact(model, torch.ones(t), torch.ones(t), o)
    assert contact.activation[:, 0].max() == 0
    assert paired.activation[:, 0].min() > 0.05
    p = torch.zeros(r, n, 3)
    v = torch.stack([contact.apply(model, edge, k, p) for k in range(t)])
    assert torch.isfinite(v).all()
    assert torch.count_nonzero(v[:, : r // 4]) == 0
    assert torch.count_nonzero(v[:, :, contact.region[0]]) == 0
    assert torch.count_nonzero(v[:, :, [0, n // 2]]) == 0
    assert v[:, -1, n // 4].norm(dim=-1).amin() > 0.1
    assert v.diff(dim=0).norm(dim=-1).amax() < 0.02
    assert torch.count_nonzero(p) == 0
    # A view parallel to the calf makes the local front ambiguous.
    edge.front[:] = torch.tensor([1.0, 0.0, 0.0])
    torch.testing.assert_close(contact.apply(model, edge, 0, p), p)


def test_rest_fit_preserves_waist_and_full_extension():
    from types import SimpleNamespace

    from forwardrobe.skirt.hem import Hem, HemOptions

    o = HemOptions(**read_json(ROOT / "configs/skirt.json")["hem"])
    t, n, r = 2, 64, 60
    angle = torch.arange(n) * (2 * torch.pi / n)
    u, v = torch.sin(angle)[None, :, None], torch.cos(angle)[None, :, None]
    axes = torch.eye(3).expand(t, r, 3, 3)
    m = SimpleNamespace(
        a={"init": {"outer_hem": -0.5}},
        relative_height=torch.ones(3),
        track={"fps": 30.0},
        opts=SimpleNamespace(pitch=0.004, lining=0.0),
        c=SimpleNamespace(length=0.5),
        long=0.0,
        d=torch.linspace(0.0, 1.0, r),
        signal=torch.tensor([0.0, 1.0]),
        yx=u,
        yz=v,
        bx=axes[:, :, :, 0],
        bz=axes[:, :, :, 2],
        down=torch.tensor([0.0, 1.0, 0.0]),
        root=torch.diag(torch.tensor([1.0, -1.0, -1.0])).expand(t, 3, 3),
        rails=torch.zeros(t, r, 2, 3),
    )
    m.rails[:, :, 0, 0] = -0.1
    m.rails[:, :, 1, 0] = 0.1
    hem = Hem(m, o)
    p = torch.cat(
        (
            0.2 * u.expand(r, -1, -1),
            0.5 * m.d[:, None, None].expand(-1, n, -1),
            0.1 * v.expand(r, -1, -1),
        ),
        2,
    )
    q = hem.surface(m, 0, p)
    torch.testing.assert_close(q[0], p[0])
    torch.testing.assert_close(q[-1, n // 4, 0], p[-1, n // 4, 0] - o.rest_inset)
    torch.testing.assert_close(q[..., 1:], p[..., 1:])
    assert torch.equal(hem.rest, torch.tensor([1.0, 0.0]))
    assert torch.isfinite(hem.surface(m, 1, p)).all()


def test_transfer_summary_uses_paired_drives(tmp_path, monkeypatch):
    from scripts import transfer_stats

    def load(p):
        if p.name == "transfer.json":
            return {"a": "long", "b": "regular"}
        if p.name == "cameras.json":
            return {"turn": {}, "step": {}}
        drive = p.parent.name
        value = {"a": 0.12, "b": 0.20}[p.stem] if drive == "turn" else 0.25
        return {
            "id": p.stem,
            "drive": drive,
            "values": {"ours": {"gap": value}, "skirt_surface": {"gap": value * 0.5}},
        }

    monkeypatch.setattr(transfer_stats, "read_json", load)
    rows = list(transfer_stats.summarize(tmp_path, bootstrap=50, skirt_surface=True))
    all_drives = next(row for row in rows if row["drive"] == "all" and row["group"] == "skirt")
    assert all_drives["n"] == 2
    assert all_drives["ours"] == pytest.approx(0.205)
    assert all_drives["skirt_surface"] == pytest.approx(0.1025)
    assert all_drives["delta"] == pytest.approx(-0.1025)


def test_short_skirt_slides_only_on_a_raised_side():
    from types import SimpleNamespace

    from forwardrobe.skirt.hem import Hem, HemOptions

    n = 128
    hem = Hem.__new__(Hem)
    hem.options = HemOptions(**read_json(ROOT / "configs/skirt.json")["hem"])
    hem.tilt = torch.ones(11, 1, 1)
    height = torch.linspace(0.0, 1.0, 100)
    rails = torch.zeros(11, 100, 2, 3)
    rails[:, :, :, 1] = height[None, :, None] * 0.5
    model = SimpleNamespace(
        rails=rails,
        signal=torch.ones(11),
        track={"fps": 30.0},
        opts=SimpleNamespace(pitch=0.005),
        c=SimpleNamespace(length=0.50, ux=torch.sin(torch.arange(n) * (2 * torch.pi / n))),
    )
    assert hem._raised_leg(model) is None
    rails[4:8, :, 0, 1] *= -1.0
    strength, axis, sides = hem._raised_leg(model)
    assert torch.isfinite(axis).all()
    assert strength[5, 0] > 0.85
    assert strength[3, 0] < strength[4, 0] < strength[5, 0]
    assert not strength[:, 1].any()
    assert not sides[:, [0, n // 2]].any()
    assert sides[0, 3 * n // 4] > 0.8 and sides[0, n // 4] == 0.0
    model.c.length = 0.94
    assert hem._raised_leg(model) is None
