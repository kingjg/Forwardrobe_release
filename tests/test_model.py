import hashlib

import pytest
import torch
from safetensors.torch import load_file

from forwardrobe import inference
from forwardrobe.data import CHECKPOINTS, ROOT, read_json
from forwardrobe.dynamic import Forwardrobe, prepare_graph, windows
from forwardrobe.label import Labeler
from forwardrobe.playback import Playback
from forwardrobe.residual import Coefficients, pose
from forwardrobe.vlm import DIM


def sample():
    torch.manual_seed(44)
    n = 80
    cloth = torch.arange(n) % 2 == 0
    centers = torch.rand(n, 3) * 0.05
    a = prepare_graph(
        {
            "centers": centers,
            "cloth": cloth,
            "outer": cloth,
            "membership": cloth.float(),
            "dino": torch.randn(768),
            "vlm": torch.randn(DIM),
            "scaling": torch.full((n, 3), 0.005),
            "rotation": torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
            "shs": torch.rand(n, 1, 3),
            "opacity": torch.rand(n, 1),
            "weights": torch.rand(n, 55).softmax(1),
            "transform_mat_neutral_pose": torch.eye(4).repeat(55, 1, 1),
            "shape_offset": torch.zeros(n, 3),
        }
    )
    m = {
        "pose": torch.randn(4, 55, 3),
        "trans": torch.rand(4, 3),
        "count": 4,
        "indices": list(range(4)),
        "loc": {t: t for t in range(4)},
        "matrices": torch.eye(4).repeat(4, 55, 1, 1),
    }
    return a, m


def test_clamped_windows():
    _, m = sample()
    features = windows(m, [0, 3])
    assert features.shape == (2, 15, 405)
    assert features[0, :8, 135:].abs().max() == 0
    assert features[1, -1, 135:].abs().max() == 0
    torch.testing.assert_close(features[:, 7, 132:135], m["trans"][[0, 3]])


@torch.inference_mode()
def test_playback_matches_direct():
    a, m = sample()
    net = Forwardrobe().eval()
    cfg = Coefficients(position=0.49, skin=0.65, color=0.92, opacity=0.76, shape=0.44)
    cached = Playback(net, a, m, cfg, batch=3)
    for t in (0, 3):
        direct = pose(a, m, t, net.deform(a, m, t), cfg)
        frame = cached(t)
        for x, y in zip(
            direct, (frame.xyz, frame.q, frame.scale, frame.opacity, frame.color), strict=True
        ):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)


def test_labeler_checkpoint():
    path = CHECKPOINTS / "labeler.safetensors"
    if not path.exists():
        pytest.skip("Checkpoint bundle not installed")
    meta = read_json(ROOT / "configs/checkpoints.json")[path.name]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    model = Labeler()
    model.load_state_dict(load_file(path))
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]


def test_stage_gradients():
    net = Forwardrobe()
    for stage in ["static", "dynamic", "joint"]:
        net.stage(stage)
        assert all(p.requires_grad == (stage != "dynamic") for p in net.static.parameters())
        assert all(p.requires_grad == (stage != "static") for p in net.adapter.parameters())


def test_initialized_playback_uses_seam_weights_without_a_network(tmp_path, monkeypatch):
    a, m = sample()
    a["weights"].zero_()
    a["weights"][:, 1] = 1
    m["matrices"][2, 1, 0, 3] = 0.2
    monkeypatch.setattr(inference, "model", lambda _: pytest.fail("unexpected checkpoint load"))
    play = inference.playback(a, m, tmp_path, None)
    frame = play(2)
    torch.testing.assert_close(frame.xyz, a["centers"] + m["trans"][2] + torch.tensor([0.2, 0, 0]))
    torch.testing.assert_close(frame.color, a["shs"][:, 0])
    torch.testing.assert_close(frame.scale, a["scaling"])
    torch.testing.assert_close(frame.opacity, a["opacity"].flatten())
    torch.testing.assert_close(frame.q, a["rotation"])
