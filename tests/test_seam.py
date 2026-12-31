import pytest
import torch

from forwardrobe.field import integrate
from forwardrobe.seam import Continuity, initialize
from forwardrobe.vlm import feature, normalize, policy, resolve


@pytest.mark.parametrize("kind", ["pants", "shorts", "jumpsuit", "unknown", "skirt over pants"])
def test_separate_legs(kind):
    assert not policy({"category": kind, "length": "maxi", "fit": "loose"})["use_seam_close"]


def test_two_prompt_resolution():
    p = resolve('{"lower_garment_type":"dress","length":"maxi"}', "pants")
    assert not p["use_seam_close"]
    assert resolve("invalid", "Skirt.")["use_seam_close"]
    assert feature(normalize("{}")).sum() == 6


def avatar():
    x = torch.linspace(0.06, 0.22, 12)
    y = torch.linspace(-0.9, -0.1, 72)
    centers = torch.cartesian_prod(torch.cat((-x, x)), y, torch.zeros(1))
    n = len(centers)
    weights = torch.zeros(n, 55)
    weights[:, 1] = 1
    weights[0] = 0
    weights[0, 10] = 1
    prob = torch.zeros(n, 2)
    prob[:, 1] = 1
    prob[-1] = torch.tensor([1.0, 0.0])
    a = {
        "query_points": centers,
        "offset_xyz": torch.zeros_like(centers),
        "joints": torch.zeros(55, 3),
        "skinning_weights": weights,
        "opacity": torch.ones(n, 1),
        "rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        "scaling": torch.full_like(centers, 0.01),
    }
    grid = torch.zeros(1, 55, 3, 3, 3)
    grid[:, 2] = 1
    return (
        a,
        {"point_probs": prob, "dino": torch.zeros(768)},
        (grid, torch.tensor([[-1.0, 1.0]] * 3)),
    )


def test_skirt_contraction_and_protected_points():
    a, labels, field = avatar()
    asset, stats = initialize(a, labels, {"category": "skirt"}, field, Continuity(width=0.4))
    assert stats["samples_per_gaussian"] == 13
    assert 0 < stats["edited_points"] < stats["garment_points"]
    old, new = a["query_points"], asset["centers"]
    assert torch.equal(old[:, 1:], new[:, 1:])
    assert (new[:, 0].abs() <= old[:, 0].abs()).all()
    assert (new[:, 0] * old[:, 0] >= 0).all()
    keep = asset["protected"] | ~asset["cloth"]
    assert keep[0] and keep[-1]
    assert torch.equal(old[keep], new[keep])
    assert torch.equal(a["skinning_weights"][keep], asset["weights"][keep])
    assert torch.allclose(asset["weights"][~keep, 2], torch.ones_like(new[~keep, 0]))


def test_pants_preserve_every_gaussian():
    a, labels, _ = avatar()
    asset, stats = initialize(a, labels, {"category": "pants"}, None)
    assert stats["samples_per_gaussian"] == 0
    assert torch.equal(asset["centers"], a["query_points"])
    assert torch.equal(asset["weights"], a["skinning_weights"])


def test_ellipsoid_quadrature_uses_rotated_axes():
    x = torch.linspace(-1, 1, 5).square()[None, None, :].expand(5, 5, 5)
    grid = torch.stack((x, 1 - x))[None]
    centers = torch.zeros((2, 3))
    scales = torch.tensor([[0.5, 0.0, 0.0]] * 2)
    q = torch.tensor([[1.0, 0, 0, 0], [0.70710678, 0, 0, 0.70710678]])
    weights, inside = integrate(centers, scales, q, grid, torch.tensor([[-1.0, 1.0]] * 3), chunk=1)
    assert inside == 1
    torch.testing.assert_close(weights.sum(1), torch.ones(2))
    assert float(weights[0, 0]) == pytest.approx((0.25 + 0.6) / 5.8, abs=1e-6)
    assert float(weights[1, 0]) < 1e-6
