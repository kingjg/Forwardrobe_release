"""Local 3D transition from the old LHM body volume into the periodic cloth."""

import torch
from scipy.spatial import cKDTree

from .pattern import smoothstep


def label_consensus(a, rest, height):
    """Find isolated missed tags *inside* a strong garment neighborhood.

    Forearms occlude the skirt in the reference and can leave tiny clusters
    classified as neither protected skin nor cloth. Only consider leg-bound,
    interior splats. Require agreement at two radii in the neutral geometry.
    Never change the original segmentation or edit protected points.
    """
    valid = a["opacity"].flatten() > 0.25
    region = (height > 0.22) & (height < 0.82)
    leg = a["weights"][:, [1, 2, 4, 5]].sum(1) > 0.84
    selected = torch.where(region & ~a["cloth"] & ~a["protected"] & leg)[0]
    data = torch.where(valid)[0]
    keep = torch.zeros_like(a["cloth"])
    if len(selected) == 0 or len(data) < 96:
        return keep
    tree = cKDTree(rest[data].detach().cpu().numpy())
    dist, nb = tree.query(rest[selected].detach().cpu().numpy(), k=96)
    close = torch.as_tensor(dist[:, 31] < 0.042, device=rest.device)
    neighbors = data[torch.as_tensor(nb, device=rest.device)]
    agree = (a["cloth"] & ~a["protected"])[neighbors]
    strong = (agree[:, :32].sum(1) >= 27) & (agree.sum(1) >= 88)
    keep[selected] = strong & close
    return keep


def waist_taper(model, t, positions, amount):
    """Embed the top rings into the existing opaque volume and release gradually.

    The taper is defined in metres to avoid a shelf on short dresses, including
    side views. It is not applied to the legs or any of the LHM body points.
    """
    y = model.c.height
    center = model.c0[t, :, None, :]
    radial = positions - center
    axis = model.down
    horizontal = radial - (radial @ axis)[..., None] * axis
    taper = 1.0 - smoothstep((y - 0.025) / min(0.23, model.c.length * 0.55))
    return positions - horizontal * (amount * taper)[:, None, None]


def rim_shade(c, tex, amount):
    """Limit specular/background leakage near a partly transparent source hem.

    Compare to the *same* columns slightly above the hem. Do not tint white
    fabric or use adjacent video frames.
    """
    h, _w = tex.shape[:2]
    stop = round(0.940 * h)
    start = round(0.895 * h)
    previous = tex[start:stop].median(dim=0).values
    cap = (previous + 0.15).clamp_max(1)
    q = smoothstep((c.height / c.length - 0.935) / 0.05)[:, None, None]
    excess = (tex - cap[None]).clamp_min(0.0)
    return tex - q * amount * excess


def source_correction(c, positions, weight, shoulder):
    """Remove a projected length bias once, in the fitted reference pose.

    Estimate an offset in metres using only the closest, visible arc of the
    intact hem. A ground-skimming gown needs a little more support off-axis.
    """
    xyz = positions[-1]
    uv = xyz @ c.camera.T
    front = c.uz > 0.50
    row = uv[:, 1] / uv[:, 2].clamp_min(0.01)
    target = c.source_bottom - 0.75 - c.rise_px
    bias = target - torch.quantile(row[front], 0.83)
    dz = xyz[front, 2].median()
    shift = (bias * dz / c.camera[1, 1]).clamp(-0.022, 0.025)
    length_weight = max(0.0, min(1.0, (c.length - 0.635) / 0.25))
    drop = weight * shift + length_weight * shoulder * c.ux.square()
    return (c.height / c.length).pow(2.25)[:, None] * drop[None]


def diffuse_coverage(a, c, rest, height):
    """Find very broad, leg-driven splats projected on known source material.

    These splats can leak across the two sides of a lifted skirt. Only reduce
    their footprint, without deleting any body centers or changing their RGB.
    The contact prior explicitly excludes hands, ankles and feet.
    """
    if c.registration is None:
        raise ValueError("Reference projection is required for footprint limits")
    ref = c.registration
    mats = ref["source"]["matrices"][0]
    blend = (a["weights"] @ mats[:, :3, :].flatten(1)).view(-1, 3, 4)
    xyz = (
        (blend[:, :, :3] @ rest[:, :, None]).squeeze(2) + blend[:, :, 3] + ref["source"]["trans"][0]
    )
    p = xyz @ c.camera.T
    u, v = (p[:, :2] / p[:, 2:].clamp_min(0.01)).round().long().unbind(-1)
    mask = ref["safe"]
    h, w = mask.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (p[:, 2] > 0.01)
    occupied = mask[v.clamp(0, h - 1), u.clamp(0, w - 1)] * inside
    limb = a["skinning_weights"][:, [1, 2, 4, 5]].sum(1)
    candidate = ~a["protected"] & ~a["cloth"] & (limb > 0.80)
    scale = a["scaling"].amax(1)
    extent = smoothstep((scale - 0.018) / 0.017)
    rim = smoothstep((height - 0.16) / 0.24) * smoothstep((1.07 - height) / 0.11)
    return candidate * occupied * extent * rim


def steady_cage(model, strength, sigma):
    """Attenuate small pose-estimation impulses in metric space.

    A soft distance limit guards fast poses. Use a single smooth displacement
    field rather than filtering pixels, UV samples or Gaussian colors over time.
    """
    from .drape import bounded_shift, time_filter

    y = model.d[None, :, None]
    amount = strength * (0.28 + 0.72 * y) * (1.0 - model.signal[:, None, None])
    fps = model.track.get("fps", 30.0)
    nrows = model.cage.shape[1]
    rows = torch.linspace(0, len(model.d) - 1, nrows, device=y.device).round().long()
    if nrows < 2 or len(model.c0) < 2:
        return
    for field, bound in [("c0", 0.016), ("ax", 0.009), ("az", 0.009), ("delta", 0.013)]:
        value = getattr(model, field)
        smooth = time_filter(value, sigma * fps / 30.0)
        setattr(model, field, value + amount * bounded_shift(smooth - value, bound))
    cage = model.cage
    change = time_filter(cage, sigma * fps / 30.0) - cage
    model.cage = cage + amount[:, rows, None, :] * bounded_shift(change, 0.009)


def duplicate_rim(a, rest, height, length):
    """Detect outer, thigh-driven duplicates by geometry and color agreement.

    Only candidate points in a narrow band around the source hem are queried.
    A majority of their neighbors must be cloth, and many must independently
    agree on color. Exclude the protected set, feet and the inner limb volume.
    """
    from .geometry import guide_legs

    valid = a["opacity"].flatten() > 0.25
    limb = a["weights"][:, [1, 2, 4, 5]].sum(1)
    band = (height > 0.73) & (height < 0.989) & (limb > 0.90)
    chosen = torch.where(~a["cloth"] & ~a["protected"] & band)[0]
    candidates = torch.where(valid)[0]
    mask = torch.zeros_like(a["cloth"])
    if len(candidates) < 96 or not len(chosen):
        return mask
    rails = guide_legs(a, a["joints"][None], height[chosen] * length)[0]
    distance = (rails - rest[chosen, None]).norm(dim=-1).amin(1)
    tree = cKDTree(rest[candidates].detach().cpu().numpy())
    d, j = tree.query(rest[chosen].detach().cpu().numpy(), k=96)
    nb = candidates[torch.as_tensor(j, device=rest.device)]
    color = a["shs"][:, 0]
    alike = (color[nb] - color[chosen, None]).norm(dim=-1) < 0.087
    cloth = (a["cloth"] & ~a["protected"])[nb]
    matched = ((alike & cloth).sum(1) >= 36) & (cloth.sum(1) >= 56)
    compact = torch.as_tensor(d[:, 47] < 0.059, device=rest.device)
    mask[chosen] = matched & compact & (distance > 0.094)
    return mask


def exterior_material(a, c, rest, height, extend=0.0):
    """Return confidence that a broad, unlabeled exterior splat is duplicate fabric.

    A mid-skirt point must have both 3D consensus and colour consensus. A
    raised front can hide the rear panel completely, so an additional narrow
    branch for that case uses the lower chart's colour distribution. It only
    operates on large, strongly chromatic splats outside the core shin volume.
    """
    from .geometry import guide_legs

    out = torch.zeros_like(height)
    valid = a["opacity"][:, 0] > 0.25
    limb = a["weights"][:, [1, 2, 4, 5]].sum(1)
    size = a["scaling"].amax(1)
    choose = (height > 0.51) & (height < 1.045) & (limb > 0.89) & (size > (0.012 - 0.008 * extend))
    idx = torch.where(choose & ~a["cloth"] & ~a["protected"])[0]
    source = torch.where(valid)[0]
    if not len(idx) or len(source) < 96:
        return out
    rails = guide_legs(a, a["joints"][None], height[idx] * c.length)[0]
    radius = (rails - rest[idx, None]).norm(dim=-1).amin(1)
    tree = cKDTree(rest[source].detach().cpu().numpy())
    dist, neigh = tree.query(rest[idx].detach().cpu().numpy(), k=96)
    nb = source[torch.as_tensor(neigh, device=rest.device)]
    color = a["shs"][:, 0]
    same = (color[nb] - color[idx, None]).norm(dim=-1) < 0.107
    known = (a["cloth"] & ~a["protected"])[nb]
    compact = torch.as_tensor(dist[:, 47] < 0.060, device=rest.device)
    pair = (known.sum(1) >= 68) & (torch.logical_and(same, known).sum(1) >= 46)
    agree = (pair & compact & (radius > 0.090) & (height[idx] < 0.99)).float()
    if c.rise_m > 0.025:
        # Estimate the dominant material colour, skipping the last row where
        # the opacity of the original photo is uncertain. Keep skin-like or
        # mixed-colour cases conservative.
        patch = c.front[round(len(c.front) * 0.62) : round(len(c.front) * 0.92) : 4, ::5].reshape(
            -1, 3
        )
        center = patch.median(0).values
        chroma = center.max() - center.min()
        spread = (patch - center).norm(dim=-1).median()
        evidence = smoothstep((chroma - 0.30) / 0.18) * smoothstep((0.20 - spread) / 0.12)
        hue = 1.0 - smoothstep(((color[idx] - center).norm(dim=-1) - 0.087) / 0.065)
        exterior = smoothstep((radius - 0.046) / 0.026) * smoothstep((size[idx] - 0.012) / 0.017)
        if extend:
            # Require closely matching high chroma for the smaller splats.
            # This branch does not edit protected ankle or foot points.
            tight = smoothstep((chroma - 0.38) / 0.18) * smoothstep((0.13 - spread) / 0.07)
            outer = smoothstep((radius - 0.036) / 0.015) * smoothstep((size[idx] - 0.004) / 0.004)
            near = torch.as_tensor(dist[:, 47] < 0.073, device=rest.device)
            match = 1.0 - smoothstep(((color[idx] - center).norm(dim=-1) - 0.091) / 0.049)
            support = (known & (same | (color[nb] - center).norm(dim=-1).lt(0.16))).sum(1) >= 3
            agree = torch.maximum(agree, extend * tight * outer * match * near * support)
        agree = torch.maximum(agree, evidence * exterior * hue * compact)
    out[idx] = agree
    return out


def expand_cluster(a, rest, height, length, seed):
    """Avoid breaking a connected group of misclassified cloth into two islands.

    Test 3D proximity to high-confidence detections and consistency with nearby
    material before allowing small neighbours to join the original group.
    """
    from .geometry import guide_legs

    core = torch.where(seed > 0.95)[0]
    if not len(core):
        return seed
    limb = a["weights"][:, [1, 2, 4, 5]].sum(1)
    torso = (height > 0.51) & (height < 0.946) & (limb > 0.89)
    idx = torch.where(torso & ~a["protected"] & ~a["cloth"] & (seed < 0.95))[0]
    if not len(idx):
        return seed
    tree = cKDTree(rest[core].detach().cpu().numpy())
    d, j = tree.query(rest[idx].detach().cpu().numpy())
    closest = core[torch.as_tensor(j, device=rest.device)]
    rgb = a["shs"][:, 0]
    same = (rgb[idx] - rgb[closest]).norm(dim=-1) < 0.21
    candidate = idx[same & torch.as_tensor(d < 0.043, device=rest.device)]
    known = torch.where(a["opacity"][:, 0] > 0.25)[0]
    if not len(candidate) or len(known) < 96:
        return seed
    rails = guide_legs(a, a["joints"][None], height[candidate] * length)[0]
    radius = (rails - rest[candidate, None]).norm(dim=-1).amin(1)
    tree = cKDTree(rest[known].detach().cpu().numpy())
    d, nb = tree.query(rest[candidate].detach().cpu().numpy(), k=96)
    nbr = known[torch.as_tensor(nb, device=rest.device)]
    cloth = (a["cloth"] & ~a["protected"])[nbr]
    matches = (rgb[candidate, None] - rgb[nbr]).norm(dim=-1) < 0.15
    nearby = torch.as_tensor(d[:, 47] < 0.060, device=rest.device)
    select = nearby & (radius > 0.089) & (cloth.sum(1) >= 65) & ((matches & cloth).sum(1) >= 16)
    out = seed.clone()
    out[candidate[select]] = 1.0
    return out


def regularize_rim(hem, radius):
    """Circular kernel in rest material coordinates, preserving the mean length."""
    if radius <= 0:
        return hem
    import torch.nn.functional as F

    k = min(len(hem) // 2, round(3 * radius))
    q = torch.arange(-k, k + 1, device=hem.device, dtype=hem.dtype)
    kernel = torch.softmax(-0.5 * (q / radius) ** 2, 0)
    return F.conv1d(F.pad(hem[None, None], (k, k), mode="circular"), kernel[None, None])[0, 0]


def streamline(model, amount):
    """Damp sub-centimetre driving oscillations while preserving the current contacts.

    Operate on axes and cage displacements. The spring stays active, and the
    foot columns remain tightly pinned even during sudden changes in support.
    """
    from .drape import bounded_shift, time_filter

    fps = model.track.get("fps", 30.0)
    if len(model.signal) < 3 or not amount:
        return
    intensity = amount * model.signal
    gate = intensity[:, None, None] * (0.72 + 0.28 * model.d[None, :, None])
    for name, maximum in [("c0", 0.0065), ("ax", 0.004), ("az", 0.004), ("delta", 0.005)]:
        value = getattr(model, name)
        offset = time_filter(value, 1.54 * fps / 30.0) - value
        setattr(model, name, value + gate * bounded_shift(offset, maximum))
    correction = time_filter(model.cage, 1.25 * fps / 30.0) - model.cage
    model.cage = model.cage + intensity[:, None, None, None] * bounded_shift(correction, 0.004)


class Underlayer:
    """Bind uncertain groups inside the nearest leg silhouette instead of cutting them out.

    Only the leg-bound outside of the rest volume in a cloth neighbourhood is
    eligible. The displacement fades near real openings, ankles and the waist.
    The affected set and its attachment side are fixed once per avatar.
    """

    def __init__(self, a, rest, height, length, rows):
        from .geometry import guide_legs

        limb = a["weights"][:, [1, 2, 4, 5]].sum(1)
        region = (height > 0.34) & (height < 0.94) & (limb > 0.82)
        idx = torch.where(region & ~a["protected"] & ~a["cloth"])[0]
        samples = torch.where(a["opacity"][:, 0] > 0.25)[0]
        self.idx = idx[:0]
        if not len(idx) or len(samples) < 96:
            return
        d, j = cKDTree(rest[samples].detach().cpu().numpy()).query(
            rest[idx].detach().cpu().numpy(), k=96
        )
        nb = samples[torch.as_tensor(j, device=rest.device)]
        fabric = (a["cloth"] & ~a["protected"])[nb]
        rails = guide_legs(a, a["joints"][None], height[idx] * length)[0]
        distance, side = (rest[idx, None] - rails).norm(dim=-1).min(1)
        support = smoothstep((fabric.float().mean(1) - 0.46) / 0.22)
        exterior = smoothstep((distance - 0.073) / 0.021)
        interior = smoothstep((height[idx] - 0.34) / 0.095) * smoothstep(
            (0.94 - height[idx]) / 0.094
        )
        dense = torch.as_tensor(d[:, 47] < 0.070, device=rest.device)
        confidence = support * exterior * interior * dense
        keep = confidence > 0.01
        self.idx = idx[keep]
        self.row = (height[self.idx] * (rows - 1)).round().long()
        self.side = side[keep]
        self.weight = confidence[keep, None]

    def apply(self, b, rails, strength):
        from dataclasses import replace

        i = self.idx
        if not len(i):
            return b
        bone = rails[self.row, self.side]
        local = b.xyz[i] - bone
        length = local.norm(dim=-1, keepdim=True)
        compact = bone + local * (0.051 * torch.tanh(length / 0.051) / length.clamp_min(1.0e-6))
        influence = self.weight * strength
        xyz = b.xyz.index_copy(0, i, torch.lerp(b.xyz[i], compact, influence))
        sc = b.scale[i]
        support = sc * (0.011 / sc.amax(1, keepdim=True).clamp_min(0.011))
        scale = b.scale.index_copy(0, i, torch.lerp(sc, support, influence))
        return replace(b, xyz=xyz, scale=scale)
