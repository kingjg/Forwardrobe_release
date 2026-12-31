"""Mid-plane contraction and Gaussian-aware skinning for skirt-like garments."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from .data import ROOT, common, read_json, selected, write_json
from .field import field_grid, integrate
from .render import joint_matrices, lbs, load
from .vlm import feature, policy

BANDS = 36


def smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def hem_support(a, centers, cloth, pelvis):
    """Exclude toes and isolated lower labels from both contraction and LBS resampling."""
    y = centers[:, 1]
    bones = a["skinning_weights"].argmax(-1)
    foot = (bones == 10) | (bones == 11)
    ankle = (bones == 7) | (bones == 8)
    lower = cloth & (y <= pelvis) & ~foot & (a["opacity"][:, 0] > 0.15)
    if lower.sum() < 24:
        return None, cloth & (y <= pelvis)
    # The most distal garment prediction is often a stray heel, especially on long dresses.
    hem = torch.quantile(y[lower], 0.006)
    if ankle.sum() >= 16:
        start = torch.quantile(a["query_points"][ankle, 1], 0.80)
        hem = torch.maximum(hem, start - 0.009)
    return float(hem), cloth & (foot | (y < hem))


def paired_bands(x, height, valid):
    """Measure each side independently. Smoothing never makes an invalid band editable."""
    level = np.minimum((height * BANDS).astype(int), BANDS - 1)
    spans = np.full((BANDS, 2, 2), np.nan)
    bins = {}
    for j in range(BANDS):
        sides = [np.flatnonzero(valid & (level == j) & (sign * x > 0)) for sign in (-1, 1)]
        if min(map(len, sides)) < 3:
            continue
        bins[j] = sides
        for k, ii in enumerate(sides):
            spans[j, k] = np.quantile(np.abs(x[ii]), [0.02, 0.98])
    medial = spans[:, :, 0]
    weights = gaussian_filter1d(np.isfinite(medial).astype(float), 1.0, axis=0)
    smoothed = gaussian_filter1d(np.nan_to_num(medial), 1.0, axis=0) / weights.clip(1e-7)
    return level, bins, spans, smoothed


@torch.no_grad()
def outer_hem(a, labels, reference, track):
    """Estimate a canonical hem only where a skirt overlaps separate leg coverings.

    The image and camera must refer to frame zero. SegFormer classes 5, 6,
    and 7 denote skirt, trousers and dress. Membership remains unchanged.
    """
    if reference.ndim != 2:
        raise ValueError("Expected a single reference label map")
    skirt = (reference == 5) | (reference == 7)
    legwear = reference == 6
    if skirt.sum() < 80 or legwear.sum() < 80:
        return None
    x = a["query_points"] + a["offset_xyz"]
    h, w = reference.shape
    mat = joint_matrices(a, {"pose": track["pose"][:1]})[0]
    xyz, _ = lbs(a, x, a["skinning_weights"], a["rotation"], mat, track["trans"][0])
    z = xyz @ track["K"].T
    u, v = (z[:, :2] / z[:, 2:].clamp_min(0.001)).floor().long().T
    y = x[:, 1]
    valid = (
        (u >= 0)
        & (u < w)
        & (v >= 0)
        & (v < h)
        & (z[:, 2] > 0)
        & (y <= a["joints"][0, 1])
        & (labels["point_probs"][:, 1] > 0.5)
        & (a["opacity"][:, 0] > 0.25)
    )
    v, u = v.clamp(0, h - 1), u.clamp(0, w - 1)
    fabric = valid & skirt[v, u]
    legs = valid & legwear[v, u]
    if min(int(fabric.sum()), int(legs.sum())) < 80:
        return None
    hem = torch.quantile(y[fabric], 0.025)
    below = valid & (y < hem - 0.055)
    if below.sum() < 80 or (below & legs).sum() < 0.60 * below.sum():
        return None
    # Leave a small overlap at the boundary for occluded edge samples.
    return float(hem - 0.014)


@dataclass(frozen=True)
class Continuity:
    width: float = 0.10
    long_width: float = 0.25
    mass_weight: float = 0.78
    strength: float = 1.0
    threshold: float = 0.5
    taper: float = 0.15
    hem_power: float = 1.0
    hem_width: float = 0.0

    def __post_init__(self):
        if not (0.5 <= self.hem_power <= 3.0 and 0 <= self.hem_width <= 0.95):
            raise ValueError("Invalid hem support parameters")
        if not (0 < self.width <= 1 and 0 < self.long_width <= 1 and 0 < self.taper <= 1):
            raise ValueError("Invalid seam width or taper")
        if not (0 <= self.mass_weight <= 1 and 0 <= self.strength <= 1 and 0 < self.threshold < 1):
            raise ValueError("Invalid confidence or contraction")


def contraction(a, x, cloth, long, cfg, hem_limit=None):
    """Compute a distance-decaying gamma per point in each paired height band."""
    pelvis = a["joints"][0, 1]
    hem, protected = hem_support(a, x, cloth, pelvis)
    strength = torch.zeros_like(x[:, 0])
    outer = torch.zeros_like(cloth)
    if hem is None:
        return strength, outer, protected, hem
    if hem_limit is not None and hem < hem_limit:
        hem = hem_limit
        protected = protected | (cloth & (x[:, 1] < hem))
    top = min(float(pelvis), float(torch.quantile(x[cloth, 1], 0.72 if long else 0.84)))
    if top - hem < 0.012:
        return strength, outer, protected, hem
    pos = x.detach().cpu().numpy()
    opacity = a["opacity"][:, 0].detach().cpu().numpy()
    density = opacity.clip(0.15, 1.0)
    valid = (cloth & ~protected).cpu().numpy() & (pos[:, 1] <= top) & (opacity > 0.05)
    y = np.clip((pos[:, 1] - hem) / (top - hem), 0.0, 1.0)
    _, bins, spans, inner = paired_bands(pos[:, 0], y, valid)
    width = cfg.long_width if long else cfg.width
    distance = np.abs(pos[:, 0])
    gamma = np.zeros_like(y)
    boundary = np.zeros(len(y), bool)
    for j, sides in bins.items():
        bottom = smooth(1.0 - (j + 0.5) / (0.48 * BANDS))
        extent = width
        if cfg.hem_width:
            extent += bottom * (cfg.hem_width - width) * (1.0 if long else 0.3)
        power = 1.0 + bottom * (cfg.hem_power - 1.0) * (1.0 if long else 0.4)
        for k, ids in enumerate(sides):
            boundary[ids[distance[ids] >= np.quantile(distance[ids], 0.9)]] = True
            lo, hi = spans[j, k]
            limit = lo + extent * (hi - lo)
            inside = ids[distance[ids] < limit]
            if not len(inside):
                continue
            order = inside[np.argsort(distance[inside], kind="stable")]
            medial = np.interp(y[order] * BANDS - 0.5, np.arange(BANDS), inner[:, k])
            mass = density[order]
            cdf = (mass.cumsum() - 0.5 * mass) / mass.sum()
            bias = min(0.07, 0.45 / len(order))
            cdf = np.clip((cdf - bias) / (1.0 - bias), 0.0, 1.0)
            relative = np.clip((distance[order] - medial) / (limit - medial).clip(1e-5), 0.0, 1.0)
            rank = cfg.mass_weight * cdf + (1.0 - cfg.mass_weight) * relative
            if power != 1.0:
                rank = rank**power
            taper = smooth((1.0 - y[order]) / cfg.taper) * smooth(medial / 0.010)
            gamma[order] = (
                cfg.strength
                * taper
                * np.clip(1.0 - limit * rank / distance[order].clip(1e-7), 0.0, 1.0)
            )
    return (
        torch.as_tensor(gamma, device=x.device),
        torch.as_tensor(boundary, device=x.device),
        protected,
        hem,
    )


@torch.no_grad()
def initialize(a, labels, profile, field, cfg=Continuity(), hem_limit=None):
    base = a["query_points"] + a["offset_xyz"]
    membership = labels["point_probs"][:, 1]
    cloth = membership > cfg.threshold
    if not torch.isfinite(membership).all() or not cloth.any() or cloth.all():
        raise ValueError("Invalid garment mask")
    centers = base.clone()
    weights = a["skinning_weights"].clone()
    decision = policy(profile)
    strength = torch.zeros_like(membership)
    outer, protected = torch.zeros_like(cloth), torch.zeros_like(cloth)
    hem = ratio = None
    if decision["use_seam_close"]:
        strength, outer, protected, hem = contraction(
            a, base, cloth, decision["long_garment"], cfg, hem_limit
        )
        centers[:, 0] *= 1 - strength
        grid, axes = field
        ids = cloth & ~protected
        if ids.any():
            w, ratio = integrate(
                centers[ids].to(grid.device),
                a["scaling"][ids].to(grid.device),
                a["rotation"][ids].to(grid.device),
                grid,
                axes,
            )
            w = w.to(weights)
            weights[ids] = torch.where(w.sum(-1, keepdim=True) > 1e-6, w, weights[ids])
            ratio = float(ratio)
    if not torch.equal(centers[:, 1:], base[:, 1:]) or not torch.equal(
        centers[~cloth], base[~cloth]
    ):
        raise RuntimeError("Unexpected displacement outside the seam")
    if (
        not torch.allclose(weights.sum(1), torch.ones_like(strength), atol=2e-5)
        or weights.min() < 0
    ):
        raise ValueError("Non-normalized or negative skinning weights")
    return {
        "centers": centers,
        "weights": weights,
        "cloth": cloth,
        "outer": outer,
        "strength": strength,
        "membership": membership,
        "protected": protected,
        "dino": labels["dino"],
        "vlm": feature(profile),
    }, dict(
        **decision,
        config=asdict(cfg),
        hem_y_m=hem,
        inside_ratio=ratio,
        garment_points=int(cloth.sum()),
        edited_points=int((strength > 0).sum()),
        samples_per_gaussian=13 if ratio is not None else 0,
    )


def prepare_asset(folder, field, preset="inference", config=None):
    profile = read_json(folder / "vlm.json")
    a, labels = (load(folder / filename, "cpu") for filename in ("avatar.pt", "labels.pt"))
    if preset == "inference":
        config = config or read_json(ROOT / "configs/inference.json")
        cfg = Continuity(**config["seam"])
    elif preset == "spread":
        cfg = Continuity(width=0.25, long_width=0.44, taper=0.24)
    elif preset == "default":
        cfg = Continuity()
    else:
        raise ValueError(preset)
    limit = None
    if preset != "default" and policy(profile)["use_seam_close"]:
        reference = torch.from_numpy(np.array(Image.open(folder / "ref_labels.png")))
        limit = outer_hem(a, labels, reference, load(folder / "motion.pt", "cpu"))
    asset, info = initialize(a, labels, profile, field, cfg, limit)
    info.update(outer_hem=limit, preset=preset)
    torch.save(asset, folder / "asset.pt")
    write_json(folder / "init.json", info)
    return info


if __name__ == "__main__":
    import argparse

    parser = common(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--preset", choices=["default", "spread", "inference"], default="inference")
    args = parser.parse_args()
    field = field_grid()
    for row in selected(args):
        result = prepare_asset(args.run / row["id"], field, args.preset)
        print(row["id"], result["edited_points"], flush=True)
