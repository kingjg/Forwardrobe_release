"""Estimate a skirt profile and a periodic material chart from the single source.

Only the reference PNG, its labels, the SMPL-X reference pose and initialized
Gaussians are inputs. No target frame, flow, or target parsing file is read here.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, median_filter

from ..render import joint_matrices, load, posed_joints
from .geometry import neutral, skirt_length


class InsufficientMaterial(ValueError):
    """The input was valid but contains too little visible material for a new surface."""


@dataclass
class Profile:
    height: torch.Tensor
    radius: torch.Tensor
    depth: torch.Tensor
    xbias: torch.Tensor
    hem: torch.Tensor
    ux: torch.Tensor
    uz: torch.Tensor
    front: torch.Tensor
    opening: torch.Tensor
    confidence: float
    length: float
    source_bottom: float
    ref_joints: torch.Tensor
    ref_rotation: torch.Tensor
    camera: torch.Tensor
    reference_y: float
    registration: dict | None = None
    rise_px: float = 0.0
    rise_m: float = 0.0


def numpy(x):
    return x.detach().float().cpu().numpy()


def smoothstep(x):
    y = x.clamp(0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def clean_bounds(mask, py, bottom):
    """Estimate each side from the dominant connected component. Bridge hand occlusion."""
    y, x = np.where(mask)
    low = np.full(mask.shape[0], mask.shape[1], float)
    high = np.zeros(len(low))
    np.minimum.at(low, y, x)
    np.maximum.at(high, y, x)
    margin = max(11.0, 0.066 * (bottom - py))
    ids = np.where(
        (high - low > 22)
        & (np.arange(len(low)) >= py - 4)
        & (np.arange(len(low)) <= bottom - margin)
    )[0]
    if len(ids) < 30:
        raise InsufficientMaterial("Not enough paired rows for a garment profile")

    def smooth(a):
        data = np.interp(np.arange(len(low)), ids, a[ids])
        # A hand usually occludes 3-7 cm of one edge. Prefer a smoothly continued
        # contour, with a limited width increase in the occluded interval.
        w = 2 * max(4, round(0.033 * (bottom - py))) + 1
        return gaussian_filter1d(median_filter(data, w), max(3.0, 0.026 * (bottom - py)))

    lo, hi = smooth(low), smooth(high)
    width = 0.5 * (hi - lo)
    center = 0.5 * (hi + lo)
    width = gaussian_filter1d(np.maximum(width, 0.90 * gaussian_filter1d(width, 22)), 5)
    # Bridge inward dents under the hands. Avoid fitting the width to the
    # last, only partially occupied row of a curved hem.
    length = bottom - py
    section = np.arange(int(py), int(bottom))
    w0 = np.median(width[section[: max(8, len(section) // 8)]])
    w1 = np.median(width[section[-max(10, len(section) // 6) :]])
    blend = np.clip((np.arange(len(center)) - py) / max(1.0, length), 0, 1)
    floor = np.minimum((1.0 - blend) * w0 + blend * w1, width + 9.0)
    width = gaussian_filter1d(np.maximum(width, 0.975 * floor), max(4.0, 0.048 * length))
    center = gaussian_filter1d(center, max(8.0, 0.14 * length))
    center = 0.30 * center + 0.7 * np.median(center[section])
    return center, width


def leg_opening(lab, center, width, py, bot, rgb):
    """Reject holes caused by a hand or the background. Require a tall leg-labelled component."""
    y, x = np.ogrid[: lab.shape[0], : lab.shape[1]]
    field = (
        (y > py + 0.13 * (bot - py))
        & (y <= bot)
        & (np.abs(x - center[:, None]) < 0.79 * width[:, None])
    )
    leg = ((lab == 12) | (lab == 13)) & field
    num, cc, stats, _ = cv2.connectedComponentsWithStats(leg.astype("uint8"))
    keep = np.zeros_like(leg)
    for k in range(1, num):
        _, _, w, h, area = stats[k]
        if (
            h > 0.20 * (bot - py)
            and w < 0.6 * width[int((py + bot) / 2)]
            and area > 0.0025 * (bot - py) * width[int((py + bot) / 2)]
        ):
            keep |= cc == k
    if keep.any():
        # Recover the tip missed by the semantic parser using the exposed
        # leg's chromaticity, restricted to the same connected region.
        tone = np.median(rgb[keep], axis=0)
        skin = (np.linalg.norm(rgb - tone, axis=-1) < 0.30) & field
        _, pieces = cv2.connectedComponents((skin | keep).astype("uint8"))
        keep = np.isin(pieces, np.unique(pieces[keep]))
    return keep


def complete_reference(rgb, lab, mask, center, width, slit):
    """Extrapolate only within the source chart. Exclude skin, feet and the studio."""
    interior = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    # A two-pixel parser error at the silhouette can introduce bright streaks.
    valid = interior & (lab >= 4) & (lab <= 7)
    y, x = np.indices(valid.shape)
    reference = valid & (np.abs(x - center[:, None]) < 0.48 * width[:, None]) & ~slit
    if reference.sum() < 256:
        raise InsufficientMaterial("Insufficient reference material")
    upper = np.percentile(rgb[reference], 99.6, axis=0) + 0.125
    # The unobserved sides can have label spill from the studio and arms.
    border = np.abs(x - center[:, None]) > 0.67 * width[:, None]
    spill = (rgb > upper).any(-1) & (border | ((rgb.min(-1) > 0.92) & (upper.mean() < 0.90)))
    invalid = cv2.dilate((slit | spill).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    valid &= ~invalid
    if valid.sum() < 256:
        raise InsufficientMaterial("Too few trustworthy cloth texels")
    y, x = np.indices(valid.shape)
    mirror = np.rint(2 * center[:, None] - x).astype(int).clip(0, valid.shape[1] - 1)
    opposite = valid[y, mirror] & (np.abs(x - center[:, None]) < width[:, None] * 1.05)
    near = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    tex = rgb[tuple(near)].copy()
    borrow = (~valid) & opposite
    tex[borrow] = rgb[y[borrow], mirror[borrow]]
    return tex


def profile(a, pitch, weave):
    dev = a["centers"].device

    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)

    # Use the source-only fit from the original asset, not any future motion.
    source = a["source_dir"]
    rgb = np.asarray(Image.open(source / "source.png").convert("RGB")).astype(np.float32) / 255.0
    lab = np.asarray(Image.open(source / "ref_labels.png"))
    if lab.shape != rgb.shape[:2]:
        raise ValueError("Reference size mismatch")
    src = load(source / "motion.pt", dev)
    i = src["indices"].index(0)
    one = {k: src[k][i : i + 1] for k in ("pose", "trans")}
    one["matrices"] = joint_matrices(a, one)
    j = posed_joints(a, one)[0]
    rot = one["matrices"][0, 0, :3, :3]
    k = numpy(src["K"])
    uv = numpy(j) @ k.T
    uv = uv[:, :2] / uv[:, 2:]
    px, py = uv[0]
    cloth = (lab >= 4) & (lab <= 7)
    cloth[: max(0, int(py) - 15)] = False
    n, cc, stats, _ = cv2.connectedComponentsWithStats(cloth.astype("uint8"))
    if n < 2:
        return None
    mask = cc == 1 + stats[1:, 4].argmax()
    y, x = np.nonzero(mask)
    if len(y) < 500 or not (0 <= py < rgb.shape[0]):
        return None
    bot = float(np.percentile(y, 99.55))
    if bot - py < 65:
        return None
    prior = skirt_length(a)
    if prior is None:
        return None
    scale = float(j[0, 2] - 0.04) / k[1, 1]
    observed = (bot - py) * scale
    # Frontal projection has perspective and body-shape errors, hence the weak
    # metric prior. We need agreement on scale, not perfect 2D registration.
    confidence = float(np.clip(1.0 - max(0, abs(observed / prior - 1.0) - 0.07) / 0.25, 0.0, 1.0))
    if observed < 0.20 or observed > 1.16 or confidence < 0.10 or float(rot[2, 2]) > -0.68:
        return None
    length = float(np.clip(0.58 * observed + 0.42 * prior, prior - 0.038, prior + 0.038))
    try:
        center, width = clean_bounds(mask, py, bot)
    except InsufficientMaterial:
        return None
    row = np.arange(len(center))
    height = np.linspace(0.006, length, max(48, round(length / pitch)), dtype=np.float32)
    # A near-uniform grid in arc length keeps the two tangents well conditioned.
    rings = max(192, round(2 * np.pi * 0.156 / pitch / 8) * 8)
    theta = np.arange(rings, dtype=np.float32) * (np.pi * 2 / rings)
    ux, uz = np.sin(theta), np.cos(theta)
    v = (py + (bot - py) * height / length).astype(np.float32)
    cx = np.interp(v, row, center)
    rx = np.interp(v, row, width)
    # A partially occluded silhouette should remain wide enough for the thighs.
    rad = gaussian_filter1d(np.clip(rx * scale, 0.134, 0.337), max(0.5, 0.012 / pitch))
    midline = np.clip((cx - px) * scale, -0.035, 0.035)
    pos = numpy(neutral(a))
    rel = float(a["joints"][0, 1]) - pos[:, 1]
    cloth3 = numpy(a["cloth"] & ~a["protected"] & (a["opacity"][:, 0] > 0.18)) > 0.5
    ref = np.linspace(0, length, 28)
    depth = []
    for h in ref:
        ids = cloth3 & (np.abs(rel - h) < 0.035)
        z = pos[ids, 2]
        dep = 0.5 * np.ptp(np.percentile(z, [2, 98])) if len(z) > 20 else 0.092
        depth.append(dep)
    radius_z = np.interp(height, ref, gaussian_filter1d(depth, 1.2))
    radius_z = np.maximum(radius_z, 0.061 + 0.14 * rad)
    radius_z = np.minimum(radius_z, 0.158)
    # Source-conditioned arc at the hem. Robustly reject the feet in long gowns.
    bottom_y = np.zeros(mask.shape[1])
    np.maximum.at(bottom_y, x, y)
    bottom_r = int(np.clip(bot - 7, 0, len(center) - 1))
    ok = (bottom_y > bot - 0.055 * (bot - py)) & (
        np.abs(np.arange(len(bottom_y)) - center[bottom_r]) <= width[bottom_r] * 1.025
    )
    if ok.sum() < 10:
        return None
    hb = np.interp(
        center[bottom_r] + ux * (width[bottom_r] - 1),
        np.flatnonzero(ok),
        gaussian_filter1d(median_filter(bottom_y[ok], 5), 2),
    )
    arc = np.clip(hb - bot, -0.036 / scale, 0.018 / scale)
    # Avoid spurious vertical waves from fitting a stripe to an occluding hand.
    texwidth = gaussian_filter1d(rx, max(1.0, 0.038 / pitch))
    texwidth = np.maximum(texwidth, rx - 0.020 / scale)
    # At grazing incidence d(sin(theta))/d(theta) vanishes and a
    # single noisy source column can stain the whole side of a dress.
    arc_x = (2 / np.pi) * np.arcsin(np.clip(ux, -1.0, 1.0))
    chart_x = 0.28 * ux + 0.72 * arc_x
    chart_x *= 1.0 + 0.36 * (1.0 - ux**2)
    u = (cx[:, None] + texwidth[:, None] * chart_x[None] * 0.924).astype(np.float32)
    vv = (v[:, None] + arc[None] * (height[:, None] / length) ** 4).astype(np.float32)
    slit = leg_opening(lab, center, width, py, bot, rgb)
    from .openings import front_rise

    rise_px = front_rise(lab, py, bot, center, width)
    if rise_px:
        # In a high-low garment the visible shins lie *below* the
        # front hem and must not be cut out of the continuous fabric.
        slit[max(0, round(bot - 1.55 * rise_px)) :] = False
        front = np.clip((uz + 0.25) / 1.02, 0.0, 1.0)
        front = front**2 * (3.0 - 2.0 * front)
        vv = vv - (rise_px * front[None] * (height[:, None] / length) ** 2).astype("float32")
    exposure_u = None
    # Estimate print energy on clean interior, away from the occluded hem.
    interior = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    interior &= ~slit
    ygray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype="float32")
    high = np.abs(ygray - cv2.GaussianBlur(ygray, (0, 0), 2.4))
    energy = float(np.mean(high[interior])) if interior.any() else 0.0
    f = np.clip((energy - 0.008) / 0.044, 0.0, 1.0)
    print_strength = float(f * f * (3.0 - 2.0 * f))
    if weave and print_strength > 0:
        # At a grazing angle, texture coordinates based only on projected
        # width collapse. Continue the measured length around the tube.
        # Projecting a real slit is independent of the texture extension.
        exposure_u = unfold_sides(u, vv, lab, mask, center, width, scale)
        phi = np.arcsin(ux.clip(-1.0, 1.0))
        arcmap = phi * (1.0 + 0.085 * ux**2)
        unrolled = cx[:, None] + texwidth[:, None] * arcmap[None]
        u = (u + weave * print_strength * (unrolled - u)).astype("float32")
    u = unfold_sides(u, vv, lab, mask, center, width, scale)
    avoid = slit
    if slit.any():
        from .openings import exclude_exposure

        avoid = exclude_exposure(slit, scale)
    try:
        tex = complete_reference(rgb, lab, mask, center, width, avoid)
    except InsufficientMaterial:
        return None
    if avoid.any():
        from .openings import bridge_exposure

        soft = bridge_exposure(tex, avoid, scale)
        tex = (soft + (tex - soft) * print_strength).astype("float32")
    samp = cv2.remap(tex, u, vv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    opening = cv2.remap(
        slit.astype(np.float32), exposure_u if exposure_u is not None else u, vv, cv2.INTER_LINEAR
    ) * (uz[None] > 0.05)
    reg = {
        "uv": tensor(np.stack((u, vv), axis=-1)),
        "tex": tensor(tex),
        "labels": torch.tensor(lab, device=dev),
        "safe": tensor(cv2.erode((mask & ~avoid).astype(np.uint8), np.ones((15, 15), np.uint8))),
        "source": {"matrices": one["matrices"], "trans": one["trans"], "j3d": j[None], "fps": 30.0},
    }
    return Profile(
        *map(tensor, [height, rad, radius_z, midline, arc * scale, ux, uz, samp, opening]),
        confidence,
        length,
        bot,
        j,
        rot,
        src["K"],
        float(py),
        reg,
        rise_px,
        rise_px * scale,
    )


def unfold_sides(u, v, lab, mask, center, width, scale):
    """Reflect a clean portion of the source around occluded, grazing edges.

    The cut line follows the eroded cloth near fingers. This is applied in
    material coordinates once, prior to posing. No rendered frame is inpainted.
    """
    from scipy.ndimage import minimum_filter1d

    x = np.arange(mask.shape[1])[None]
    arm = (lab == 14) | (lab == 15)
    safe = mask & (distance_transform_edt(~arm) > 0.023 / scale)
    safe &= distance_transform_edt(mask) > 0.011 / scale
    direction = x - center[:, None]
    widths = []
    for s in (-1, 1):
        maximum = (safe * s * direction).max(1)
        maximum = np.minimum(maximum, width * 0.90)
        maximum = np.maximum(maximum, width * 0.58)
        size = max(3, round(0.040 / scale))
        clip = minimum_filter1d(maximum, size=size)
        widths.append(gaussian_filter1d(clip, max(2, size * 0.4)))
    xp = np.arange(len(center))
    mid = np.interp(v, xp, center)
    dist = u - mid
    side = np.where(dist > 0, np.interp(v, xp, widths[1]), np.interp(v, xp, widths[0]))
    folded = side - np.abs(np.abs(dist) - side)
    return (mid + np.sign(dist) * folded).astype("float32")
