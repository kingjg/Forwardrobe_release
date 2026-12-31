"""Lower-edge constraints in the material frame of a posed skirt."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..render import lbs
from .drape import bounded_shift, time_filter
from .geometry import guide_legs
from .pattern import smoothstep


@dataclass(frozen=True)
class HemOptions:
    """Distances are in metres. Weights interpolate between the free and supported surface."""

    band: float
    radius: float
    turn: float
    turn_height: float
    edge_weight: float
    panel_weight: float
    long_relaxation: float
    lining_clearance: float
    lining_gain: float
    lining_weight: float
    lining_onset: float
    ankle_keep: float
    angle: float
    relaxed_range: float
    long_grazing: float
    rest_inset: float
    rest_long: float
    rest_onset: float
    rest_power: float
    rest_range: float
    wrap_gain: float
    wrap_angle: float
    wrap_radius: float
    wrap_offset: float
    wrap_height: float
    wrap_threshold: float
    wrap_power: float
    wrap_sigma: float
    split_support: float
    split_onset: float
    split_range: float
    slide_distance: float
    slide_weight: float
    slide_start: float
    slide_range: float
    slide_softness: float


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def smooth_rings(p, radius):
    """Two circular box filters on the azimuthal axis of each ring."""
    n = p.shape[1]
    x = p.transpose(1, 2).reshape(-1, 1, n)
    for _ in range(2):
        x = F.avg_pool1d(F.pad(x, (radius, radius), mode="circular"), 2 * radius + 1, 1)
    return x.reshape(-1, 3, n).transpose(1, 2)


def fringe_weights(model):
    """Find leg-bound cloth at the original cut that can protrude past the new hem."""
    a = model.a
    mask = torch.zeros_like(model.relative_height)
    if a["init"].get("outer_hem") is not None:
        return mask
    weights = a["skinning_weights"]
    leg = weights[:, [1, 2, 4, 5]].sum(-1)
    ankle = weights[:, [7, 8]].sum(-1)
    toes = weights[:, [10, 11]].sum(-1)
    cut = a["cloth"] & a["protected"]
    leg_bound = (leg > 0.8) & (ankle + toes < 0.08)
    ids = torch.where(cut & (leg_bound | ((ankle < 0.94) & (toes < 0.08) & (leg + ankle > 0.9))))[0]
    if not len(ids):
        return mask
    length = model.c.length
    h = model.relative_height[ids] * length
    rails = guide_legs(a, a["joints"][None], h)[0]
    distance = (model.x0[ids, None] - rails).norm(dim=-1).amin(1)
    band = smoothstep((0.084 - (h - length).abs()) / 0.041)
    outside = smoothstep((distance - 0.038) / 0.028)
    label = smoothstep((a["membership"][ids].flatten() - 0.5) / 0.25)
    mask[ids] = band * outside * (0.42 + 0.58 * label) * leg_bound[ids]
    reg = model.c.registration
    if reg is None:
        return mask

    # Ankle-driven cloth needs confirmation from the original image. Keep
    # shoes, legs and background outside this second pass.
    source = reg["source"]
    xyz, _ = lbs(
        a,
        a["query_points"] + a["offset_xyz"],
        weights,
        a["rotation"],
        source["matrices"][0],
        source["trans"][0],
    )
    uv = xyz[ids] @ model.c.camera.T
    x, y = (uv[:, :2] / uv[:, 2:].clamp_min(0.01)).round().long().unbind(1)
    labels = reg["labels"]
    visible = labels[y.clamp(0, labels.shape[0] - 1), x.clamp(0, labels.shape[1] - 1)]
    inside = (uv[:, 2] > 0.01) & (x >= 0) & (y >= 0) & (x < labels.shape[1]) & (y < labels.shape[0])
    confirmed = inside & ((visible == 5) | (visible == 7))
    high = smoothstep((a["membership"][ids].flatten() - 0.88) / 0.09)
    distal = smoothstep((0.088 - (h - length).abs()) / 0.044)
    outer = smoothstep((distance - 0.045) / 0.018)
    eligible = (toes[ids] < 0.08) & (ankle[ids] < 0.94) & (leg[ids] + ankle[ids] > 0.9)
    mask[ids] = torch.maximum(mask[ids], distal * outer * high * confirmed * eligible)
    return mask


def opening_at(edge, points):
    """Interpolate the front and back of a periodic lower ring at a lateral position."""
    n = len(edge)
    left, right = edge[-(n // 4)], edge[n // 4]
    axis = (right - left) * 0.5
    center = (right + left) * 0.5
    u = ((points - center) * axis).sum(-1) / axis.square().sum().clamp_min(0.004)
    phase = torch.asin(u.clamp(-0.999, 0.999)) * (n / (2 * torch.pi))
    index = phase.floor().long()

    def midpoint(k):
        return 0.5 * (edge[k % n] + edge[(n // 2 - k) % n])

    return torch.lerp(midpoint(index), midpoint(index + 1), (phase - index)[:, None])


class Hem:
    def __init__(self, model, options):
        self.options = o = options
        self.fringe = fringe_weights(model)
        distance = (1.0 - model.d) * model.c.length
        self.band = smoothstep(1.0 - distance / o.band)[:, None, None]
        self.turn = (1.0 - distance / o.turn_height).clamp_min(0).square()[:, None, None]
        self.ease = smoothstep((model.d - 0.22) / 0.64)[:, None, None]
        self.rows = min(len(model.d), round(o.band / model.opts.pitch) + 1)
        self.kernel = max(1, round(o.radius / model.opts.pitch))
        self.width = 0.074 + 0.014 * model.long
        self.relax = 1.0 - o.long_relaxation * model.long
        u = model.yx
        self.flank = u.abs().pow(4.8) * u
        self.lateral = u * (1.0 - 0.18 * (1.0 - u.square()))
        self.drop = 0.049 * (1.0 - u.square()) + 0.006
        # Relaxed side panels should meet the underlying garment without
        # building a second silhouette at grazing angles.
        self.rest = (1.0 - smoothstep(model.signal / o.rest_range)) * (
            1.0 - model.long * (1.0 - o.rest_long)
        )
        self.rest_band = smoothstep((model.d - o.rest_onset) / 0.51)[:, None, None]
        self.rest_side = o.rest_inset * u * u.abs().pow(o.rest_power)
        self._frame(model)
        self.contact = (
            LegContact(model, self.spread, self.tilt, o) if model.c.length > 0.63 else None
        )
        self.slide = self._raised_leg(model)
        if model.opts.lining:
            self._anchors(model)

    def _frame(self, model):
        """Follow separated legs and return to the cloth axes as the feet cross."""
        sigma = max(0.55, 1.13 * (model.track["fps"] / 30))

        def smooth(x):
            return time_filter(x, sigma)

        lo, hi = model.rails[:, -1].unbind(1)
        span, center = (hi - lo) * 0.5, (hi + lo) * 0.5
        extension = span.norm(dim=-1, keepdim=True) / model.c.length
        spread = smooth(smoothstep((extension - 0.385) / 0.34))
        right = model.bx[:, -1]
        tangent = unit(smooth(unit(span + 0.065 * (1.0 - spread) * right)))
        side = unit(torch.lerp(right, tangent, spread))
        vertical = -model.root[:, :, 1]

        def perpendicular(x):
            return x - (x * side).sum(1, keepdim=True) * side

        down = unit(smooth(perpendicular(vertical) + 0.12 * perpendicular(model.down)))
        front = unit(torch.linalg.cross(down, side, dim=-1))
        ref = model.bz[:, -1]
        facing = smoothstep(((front * ref).sum(1, keepdim=True) + 0.12) / 0.54)
        self.front = unit(torch.lerp(ref, front, facing))
        self.side, self.down = side, down
        self.axis = unit(torch.lerp(right, side, 0.75 * spread))
        self.span = span + bounded_shift(smooth(span) - span, 0.010)
        self.center = center + bounded_shift(smooth(center) - center, 0.010)

        slope = smoothstep(((tangent * model.down).sum(1, keepdim=True).abs() - 0.36) / 0.44)
        lean = smoothstep((0.88 - (vertical * model.down).sum(1, keepdim=True)) / 0.44)
        tilt = smooth(torch.maximum(slope, lean))
        self.tilt = tilt[:, None] * spread[:, None] * model.signal[:, None, None]
        self.align = (0.1 + 0.9 * (0.36 + 0.64 * tilt)) * spread * model.signal[:, None]
        self.stride = (0.30 + 0.70 * spread[:, 0]) * model.signal
        self.spread = spread[:, 0]

    def _raised_leg(self, model):
        """Let a short hem ride up where the thigh rises above the pelvis."""
        o = self.options
        short = 1.0 - min(1.0, max(0.0, (model.c.length - 0.62) / 0.23))
        if not short:
            return None
        ends = model.rails[:, -1]
        height = (ends[..., 1] - model.rails[:, 0, :, 1]) / model.c.length
        lift = smoothstep((0.08 - height) / 0.44)
        tilt = smoothstep((self.tilt.reshape(-1, 1) - 0.21) / 0.53)
        support = lift * tilt * model.signal[:, None] * short
        if not torch.any(support):
            return None
        fps = model.track["fps"]
        strength = time_filter(support, max(0.55, fps / 30))
        reach = max(1, round(min(model.c.length * 0.49, 0.14) / model.opts.pitch))
        tangent = unit(ends - model.rails[:, -reach])
        axis = unit(time_filter(tangent, max(0.55, fps / 35)))
        u = torch.stack((-model.c.ux, model.c.ux))
        side = smoothstep((u - o.slide_start) / o.slide_range)
        return strength, axis, side

    def surface(self, model, t, p):
        o = self.options
        rim = p[-self.rows :]
        correction = (smooth_rings(rim, self.kernel) - rim) * self.band[-self.rows :]
        p = torch.cat((p[: -self.rows], rim + correction * model.signal[t]))
        radial = self.side[t] * (self.width * model.yx) + self.front[t] * (0.084 * model.yz)
        drop = self.drop * self.down[t]
        rails = model.rails[t]
        center = rails.mean(1)[:, None]
        span = (rails[:, 1] - rails[:, 0])[:, None] * 0.5
        panel = center + span * self.lateral + radial + drop
        p = torch.lerp(p, panel, self.ease * (o.panel_weight * self.tilt[t] * self.relax))
        edge = self.center[t] + self.span[t] * self.lateral + radial + drop
        p = p + self.align[t] * self.relax * o.edge_weight * self.band * (edge - p[-1:])
        p = p - o.turn * self.turn * self.stride[t] * (self.axis[t] * self.flank)
        if self.contact is not None:
            p = self.contact.apply(model, self, t, p)
        inset = model.bx[t, :, None] * self.rest_side
        p = p - self.rest[t] * (self.rest_band * inset)
        if self.slide is not None:
            strength, axes, sides = self.slide
            for i in range(2):
                axis = axes[t, i]
                signed = ((p - rails[-1, i]) * axis).sum(-1)
                amount = o.slide_softness * F.softplus(
                    (signed + o.slide_distance) / o.slide_softness
                )
                weight = strength[t, i] * sides[i] * o.slide_weight
                p = p - (amount * weight)[..., None] * axis
        return p

    def _anchors(self, model):
        n = len(model.c.ux)
        self.arc = ((2 * model.lining.side - 1) * (n // 4)) % n
        step = round(n * 0.065)
        self.wings = torch.stack(((self.arc - step) % n, (self.arc + step) % n), 1)
        self.samples = torch.arange(n, device=model.d.device)[:: max(1, n // 12)]
        phase = model.relative_height[model.lining.idx]
        inset = smoothstep((phase - 0.66) / 0.32) * 0.036
        row = (phase - inset / model.c.length).clamp(0, 1)
        self.row = (row * (len(model.d) - 1)).round().long()
        self.fade = smoothstep((phase - 0.53 + 0.35 * model.long) / 0.25)[:, None]
        ankle = smoothstep((0.142 - (1.0 - phase) * model.c.length) / 0.099)
        self.fade = self.fade * (1.0 - model.long * self.options.ankle_keep * ankle[:, None])
        self.near = smoothstep((phase - 0.63) / 0.22)[:, None]

    def lining(self, model, t, p, pos, bone):
        """Attach the inner layer to the posed sides and tuck it inside the opening."""
        o = self.options
        tilt = self.tilt[t].clamp(0, 1)
        onset = smoothstep((tilt - o.lining_onset) / (0.95 - o.lining_onset))
        reach = model.long * tilt * onset
        tip = p[self.row, self.arc]
        wings = p[self.row[:, None], self.wings].mean(1)
        center = p[:, self.samples].mean(1)[self.row]
        side = 0.53 * tip + 0.47 * wings
        radius = side - center
        length = radius.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        support = side - (0.055 / length + 0.13 * reach).clamp_max(0.52) * radius
        target = support + (pos - bone) * (0.72 * (1.0 - 0.41 * reach))
        weight = (o.lining_weight * reach).clamp_max(1.0)
        pos = torch.lerp(pos, target, weight * (model.signal[t] * self.fade))
        boundary = opening_at(p[-1], pos)
        signed = ((pos - boundary) * self.down[t]).sum(-1, keepdim=True)
        excess = 0.009 * F.softplus((signed + o.lining_clearance) / 0.009)
        active = self.near * (model.signal[t] * self.spread[t].clamp(0, 1))
        return pos - self.down[t] * o.lining_gain * excess * active


class LegContact:
    """Support a long skirt where a raised calf would collapse its side panel."""

    def __init__(self, model, spread, tilt, o):
        length = model.c.length
        long = min(1.0, (length - 0.63) / 0.24)
        dy = (model.rails[:, -1, :, 1] - model.rails[:, 0, :, 1]) / length
        lift = smoothstep((o.wrap_height - dy) / o.wrap_threshold)
        # A split can pull the lower side away from its ankle even when only
        # the opposite leg is raised. Transfer support across a tilted opening.
        split = smoothstep((tilt.reshape(-1) - o.split_onset) / o.split_range)
        opposite = smoothstep((0.12 - dy.flip(1)) / 0.40)
        lift = torch.maximum(lift, o.split_support * (split[:, None] * opposite))
        reach = lift * model.signal[:, None] * spread[:, None].clamp(0, 1).pow(o.wrap_power)
        self.activation = time_filter(
            reach * long, max(0.55, o.wrap_sigma * model.track["fps"] / 30)
        )
        self.fade = smoothstep((model.d - 0.31) / 0.44)[:, None, None]
        # Mirror the two small material arcs at the left and right of the ring.
        n = len(model.c.ux)
        steps = max(1, round(o.wrap_angle * n / (2 * torch.pi)))
        band = torch.arange(-steps, steps + 1, device=model.d.device)
        self.region = torch.stack((band - n // 4, n // 4 - band)) % n
        phi = (band / steps)[None, :, None] * torch.pi
        self.cos, self.sin = torch.cos(phi), torch.sin(phi)
        self.mask = 1.0 - smoothstep((phi.abs() / torch.pi - 0.54) / 0.46)
        stride = min(len(model.d), max(1, round(0.05 / model.opts.pitch)))
        rails = model.rails
        previous = torch.cat((rails[:, :1].expand(-1, stride, -1, -1), rails[:, :-stride]), 1)
        self.direction = unit(rails - previous)

    def apply(self, model, edge, t, p):
        o = edge.options
        leg = self.direction[t]
        axis = edge.down[t][None, None]
        offset = axis - (axis * leg).sum(-1, keepdim=True) * leg
        normal = unit(offset)
        cross = torch.linalg.cross(leg, normal, dim=-1)
        facing = (cross * edge.front[t]).sum(-1, keepdim=True)
        lateral = unit(cross * facing + 0.07 * edge.front[t])
        # Fade out a degenerate basis before it can flip across adjacent frames.
        valid = smoothstep((offset.norm(dim=-1, keepdim=True) - 0.16) / 0.43)
        valid = valid * smoothstep((facing.abs() - 0.015) / 0.20)
        center = o.wrap_offset * leg + model.rails[t]
        arc = -self.cos * normal[:, :, None] + self.sin * lateral[:, :, None]
        target = center[:, :, None] + o.wrap_radius * arc
        strength = o.wrap_gain * self.activation[t, :, None, None] * self.mask
        weight = strength * self.fade[:, None] * valid[:, :, None]
        result = p.clone()
        result[:, self.region] = torch.lerp(p[:, self.region], target, weight)
        return result
