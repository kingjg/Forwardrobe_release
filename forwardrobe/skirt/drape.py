"""Pose-space skirt cage and smooth capsule contacts for single-image garments.

All geometric fits are made in metres. No frame-specific hand annotations,
ground-truth textures, optical flow or future target images enter the cage.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .fabric import FabricOptions, Surface, local_axis
from .geometry import guide_legs
from .pattern import smoothstep


@dataclass(frozen=True)
class DrapeOptions(FabricOptions):
    pitch: float = 0.00235
    sigma: float = 0.79
    normal: float = 0.00088
    bend: float = 0.46
    folds: float = 0.006
    shading: float = 0.13
    sink: float = 0.047
    shoulder: float = -0.14
    depth: float = 1.09
    length: float = 1.005
    roundness: float = 0.055
    twist: float = 0.82
    contact: float = 1.0
    smoothing: float = 1.35
    lag: float = 0.43
    width: float = 1.0
    adjust_hem: float = 0.68
    clearance: float = 0.008
    limit: float = 0.018
    gate: float = 0.12
    anchor: float = 0.0
    elastic: float = 0.0
    weave: float = 0.0
    cuff: float = 0.0
    center_bias: float = 1.0
    flare: float = 0.0
    attachment_limit: float = 0.047
    overhang: float = 0.019
    lining: float = 0.0
    shrink: float = 0.70
    band: float = 0.128


def time_filter(q, sigma, lag=0.0):
    """Offline FIR applied to skeletal controls, replicating the first/last frame."""
    if sigma < 0.05 or q.shape[0] == 1:
        return q
    n = max(1, round(3 * sigma + abs(lag)))
    delta = torch.arange(-n, n + 1, device=q.device)
    idx = (torch.arange(len(q), device=q.device)[:, None] + delta).clamp(0, len(q) - 1)
    w = torch.softmax(-0.5 * ((delta + lag) / sigma) ** 2, 0)
    return sum(w[i] * q.index_select(0, idx[:, i]) for i in range(len(w)))


def smooth_ring_rows(x, h, sigma):
    """Distance-based Gaussian MLS with linear reproduction, including the hem."""
    d = (h[None] - h[:, None]) / sigma
    w = torch.softmax(-0.5 * d.square(), 1)
    u = (w * d).sum(1, keepdim=True)
    v = (w * d.square()).sum(1, keepdim=True)
    weights = w * (v - d * u) / (v - u.square()).clamp_min(1e-8)
    return weights @ x


def length_derivative(x):
    return torch.cat(
        (x[:, 1:2] - x[:, :1], 0.5 * (x[:, 2:] - x[:, :-2]), x[:, -1:] - x[:, -2:-1]), 1
    )


def bounded_shift(q, limit):
    length = q.norm(dim=-1, keepdim=True)
    return q * (limit * torch.tanh(length / limit) / length.clamp_min(1e-9))


def normal(x):
    return F.normalize(x, dim=-1, eps=1e-7)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def soften(x, k=0.012):
    return k * F.softplus(x / k)


def contact_offset(p, n, joints, clearance):
    """Project against two tapered thigh/shin capsules. Inputs T x V x U x 3."""
    total = torch.zeros_like(p)
    for hi, lo, r0, r1 in (
        (1, 4, 0.096, 0.067),
        (2, 5, 0.096, 0.067),
        (4, 7, 0.068, 0.044),
        (5, 8, 0.068, 0.044),
    ):
        a = joints[:, None, None, hi]
        axis = joints[:, None, None, lo] - a
        d = p - a
        t = (dot(d, axis) / dot(axis, axis).clamp_min(1e-5)).clamp(0, 1)
        delta = d - axis * t
        r = r0 + (r1 - r0) * t + clearance
        length = delta.norm(dim=-1, keepdim=True)
        amount = soften(r - length, 0.007).clamp_max(0.060)
        # Near the skeletal axis favour the known outward normal.
        v = normal(delta + n * (0.045 - length).clamp_min(0))
        v = normal(v + (0.25 - dot(v, n)).clamp_min(0) * n)
        total += v * amount
    return total


def relax(x, steps=3):
    """Anisotropic Laplacian smoother with a periodic angular coordinate."""
    for _ in range(steps):
        y = (x.roll(1, 2) + x.roll(-1, 2)) * 0.5
        z = 0.5 * (torch.cat((x[:, :1], x[:, :-1]), 1) + torch.cat((x[:, 1:], x[:, -1:]), 1))
        x = 0.35 * x + 0.22 * y + 0.43 * z
    return x


def interpolate_cage(x, h, w):
    """Bicubic, periodic interpolation of a low-resolution displacement field."""
    z = torch.cat([x[:, -2:], x, x[:, :2]], dim=1)
    u = torch.arange(w, device=x.device) / w * x.shape[1] + 2.0
    rows = torch.linspace(-1.0, 1.0, h, device=x.device)
    grid = torch.stack(torch.meshgrid(u / (z.shape[1] - 1) * 2.0 - 1.0, rows, indexing="xy"), -1)
    return F.grid_sample(
        z.permute(2, 0, 1)[None],
        grid[None],
        mode="bicubic",
        align_corners=True,
        padding_mode="border",
    )[0].permute(1, 2, 0)


class Drape(Surface):
    def __init__(self, a, m, c, opt):
        super().__init__(a, m, c, opt)
        self.opts = opt
        self.front_lift = None
        if c.rise_m > 0 and getattr(opt, "asymmetric", 0.0):
            front = smoothstep((c.uz + 0.25) / 1.02)
            self.front_lift = c.rise_m * opt.asymmetric * self.d[:, None].square() * front[None]
        self.joints = m["j3d"]
        self.track = m
        self.build_controls(m)
        self.build_cage()
        self.p = self.c.front.shape[:2]
        if opt.lining:
            from .hem_contact import Lining

            self.lining = Lining(a, c, opt)

    def build_controls(self, m):
        c, o = self.c, self.opts
        h = c.height
        d = self.d[None, :, None]
        n = len(self.root)
        # Temporal regularisation of controls only. Retain metric trajectory and
        # progressively release the fabric from the torso toward the hem.
        amount = 0.44 + 0.52 * smoothstep(d / 0.60)
        # Smooth the pelvis frame without separately smoothing Euler angles.
        r = time_filter(self.root, o.smoothing * 0.77)
        r = self.root + bounded_shift(r - self.root, 0.085)
        right = normal(r[:, :, 0])
        front = normal(torch.linalg.cross(right, r[:, :, 1], dim=-1))
        up = torch.linalg.cross(front, right, dim=-1)
        right, front, up = right[:, None], front[:, None], up[:, None]
        center = self.rails.mean(2)
        gap = (self.rails[:, :, 1] - self.rails[:, :, 0]) * 0.5
        joints = torch.cat((center, gap), -1)
        filtered = time_filter(joints, o.smoothing)
        lagged = time_filter(joints, o.smoothing, o.lag)
        fast = filtered - joints
        lag = (lagged - filtered).clamp(-0.022, 0.022)
        joints = joints + fast * amount + lag * d**1.6
        # Continuous arc across the knee. The support grows on long dresses.
        width = min(c.length * 0.137, o.roundness)
        joints = smooth_ring_rows(joints, h, width)
        center, gap = joints.split(3, -1)
        # Bound each rail independently, even through a one-frame pose jump.
        pair = torch.stack((center - gap, center + gap), 2)
        pair = self.rails + bounded_shift(pair - self.rails, o.limit)
        center = pair.mean(2)
        gap = (pair[:, :, 1] - pair[:, :, 0]) * 0.5
        center = center + o.center_bias * self.xoffset[None, :, None] * right
        # Use the projected source hem as a conservative offset in metres.
        ref = guide_legs(self.a, c.ref_joints[None], h * o.length)[0].mean(1)
        anchor = ref[-1] + c.ref_rotation[:, 2] * c.depth[-1]
        k = c.camera
        yend = anchor[1] / anchor[2] * k[1, 1] + k[1, 2]
        fix = ((c.source_bottom - yend) * anchor[2] / k[1, 1]).clamp(-0.035, 0.058)
        center = center + o.adjust_hem * fix * d**1.45 * self.down
        # Normalize the axes in 3D. A yawing leg pair must have a finite
        # thickness when viewed from the side as well as from the front.
        tangent = normal(length_derivative(center))
        vertical = normal(0.56 * (-up) + 0.44 * self.down)
        tilt = normal((1.0 - o.bend) * vertical + o.bend * tangent)
        bx = local_axis(right, -up, tilt)
        bz = local_axis(front, -up, tilt)
        x = dot(gap, bx)
        z = dot(gap, bz)
        twist = o.twist * torch.atan2(z, 0.052 + soften(x) + 0.12 * x.clamp_max(0.0))
        twist = smooth_ring_rows(twist, h, width * 1.25) * smoothstep(h[None, :, None] / 0.17)
        xaxis = bx * torch.cos(twist) + bz * torch.sin(twist)
        zaxis = bz * torch.cos(twist) - bx * torch.sin(twist)
        sep = self.span[None, :, None]
        diff = x - sep
        # In a crossing step a cloth tube retains a minimum width.
        dx = soften(diff + 0.022) - 0.022
        increment = dx - diff
        # A crossing-step gap may genuinely have a negative signed X.
        # Do not discard it when the legs separate along the depth axis.
        projected = gap.norm(dim=-1, keepdim=True)
        cross = smoothstep((projected - 0.09) / 0.12) * smoothstep((z.abs() - 0.045) / 0.12)
        increment = increment * (1.0 - cross)
        gap = gap + bx * increment
        # Distribute medial stretch without letting the surface turn inside out.
        ratio = (gap.norm(dim=-1, keepdim=True) - sep).clamp_min(0.0)
        taut = smoothstep(ratio / 0.27)
        radius = (c.radius * o.width)[None, :, None]
        radial = (radius - sep).clamp_min(0.062)
        radial = radial + o.flare * taut * d.square()
        depth = (o.depth * c.depth)[None, :, None]
        depth = depth * (1.0 - 0.105 * taut)
        self.c0 = center
        self.bx = xaxis
        self.bz = zaxis
        self.ax = xaxis * radial
        self.az = zaxis * depth
        self.delta = gap * o.spread
        self.taut = taut
        self.slack = (0.24 + 0.76 * d) * (1.0 - 0.40 * taut)
        self.dynamic = taut.amax(1).view(n)
        # Detect open strides and high knees.
        velocity = (self.rails[1:] - self.rails[:-1]).norm(dim=-1).amax((1, 2))
        velocity = torch.cat((velocity.new_zeros(1), velocity))
        peak = ratio.amax(1).flatten() + 0.70 * velocity
        self.dynamic = smoothstep((time_filter(peak[:, None], 1.2).flatten() - 0.035) / o.gate)
        self.gravity = o.sink * taut * d * self.down
        # Smooth the measured circumference over height. This avoids tracing a hand
        # indentation or a small segmentation error as a hard waist or knee ridge.
        q = torch.cat((self.ax, self.az, self.delta, self.gravity), 2)
        self.ax, self.az, self.delta, self.gravity = smooth_ring_rows(q, h, width * 0.78).split(
            3, -1
        )
        self.delta = gap + bounded_shift(self.delta - gap, o.limit)
        # Tuck the skirt under the bodice and align its side contour.
        self.ax = self.ax * (1.0 - 0.035 * (1.0 - smoothstep(d / 0.42)))

    def sheet(self, frames, iy, ix):
        c, o = self.c, self.opts
        s = c.ux[ix][None, None, :, None]
        z = c.uz[ix][None, None, :, None]

        def get(x):
            return x[frames][:, iy, None]

        p = get(self.c0) + s * get(self.ax) + z * get(self.az)
        shape = s + o.shoulder * s * (1.0 - s.square())
        p = p + get(self.delta) * shape
        p = p + get(self.gravity) * (1.0 - s.square())
        outward = normal(get(self.bx) * s + get(self.bz) * z)
        return p, outward

    def build_cage(self):
        c, o = self.c, self.opts
        dev = self.c.height.device
        nh = max(24, round(c.length / 0.018))
        nw = 72
        i = torch.linspace(0, len(c.height) - 1, nh, device=dev).round().long()
        k = torch.arange(nw, device=dev)
        k = (k * (len(c.ux) / nw)).round().long() % len(c.ux)
        anchor = None
        if o.anchor:
            from .attachment import skin_attachment

            anchor = skin_attachment(self.a, self.track, c, i, k)
            anchor = anchor + bounded_shift(time_filter(anchor, o.smoothing) - anchor, o.limit)
        offsets = []
        for j in range(0, len(self.root), 48):
            frames = slice(j, j + 48)
            target, n = self.sheet(frames, i, k)
            offset = torch.zeros_like(target)
            if anchor is not None:
                near = 1.0 - self.dynamic[frames, None, None, None]
                part = bounded_shift(anchor[frames] - target, o.attachment_limit)
                offset = o.anchor * relax(part, 4) * (0.16 + 0.84 * near)
                target = target + offset
                attachment = offset
                offset = torch.zeros_like(target)
            if o.contact:
                for _ in range(3):
                    hit = contact_offset(target + offset, n, self.joints[frames], o.clearance)
                    offset = relax(offset + 0.76 * hit, 3)
            if anchor is not None:
                offset = o.contact * offset + attachment
            offsets.append(offset)
        self.cage = torch.cat(offsets)
        self.cage = time_filter(self.cage, 0.84)
        self.cage *= (1.0 if anchor is not None else o.contact) * self.fade[i][None, :, None, None]

    def positions(self, t):
        c, o = self.c, self.opts
        p, n = self.sheet(slice(t, t + 1), slice(None), slice(None))
        p, n = p[0], n[0]
        p = p + interpolate_cage(self.cage[t], *self.p)
        ripple = self.pleats * self.slack[t]
        p = p + ripple[:, :, None] * n
        arc = c.hem[None, :, None] * self.d[:, None, None] ** 4 * o.hem
        p = p + arc * self.down
        if o.cuff:
            from .hem_contact import settle_hem

            p = settle_hem(self, t, p)
        if self.front_lift is not None:
            p = p - self.front_lift[:, :, None] * self.down
        return p
