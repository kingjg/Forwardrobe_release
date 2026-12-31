"""Optional lightweight dynamics of the periodic skirt cage.

A damped oscillator responds to driver acceleration. Jacobi distance projections
and bending relaxation distribute that displacement over the material. This is
a lightweight approximation of fabric motion.
"""

import math

import torch

from .drape import bounded_shift, contact_offset, relax, time_filter
from .pattern import smoothstep


def spring_response(target, fps, frequency, damping, limit):
    """Causal forced response x'' + 2 ζ ω x' + ω² x = −a_driver.

    Discretize the impulse response at the true frame rate. All samples before
    the clip start are at rest. A symmetric position prefilter suppresses pose
    quantization, and a soft displacement bound limits response to hard cuts.
    """
    if not (0.0 < damping < 1.0 and frequency > 0 and fps > 0 and limit > 0):
        raise ValueError("Underdamped response requires positive frequency, FPS and bound")
    if len(target) < 3:
        return torch.zeros_like(target)
    w = 2.0 * math.pi * frequency
    wd = w * math.sqrt(1.0 - damping * damping)
    n = max(4, round(fps * min(0.88, 5.0 / (damping * w))))
    x = time_filter(target, max(0.60, fps * 0.033))
    acceleration = x[2:] - 2 * x[1:-1] + x[:-2]
    acceleration = torch.cat((torch.zeros_like(x[:2]), acceleration))
    u = torch.arange(1, n + 1, device=x.device, dtype=x.dtype) / fps
    kernel = -fps * torch.sin(wd * u) * torch.exp(-damping * w * u) / wd
    # Compute in chunks in time to bound peak memory on long clips.
    z = torch.zeros_like(target)
    for lag in range(min(len(x), n)):
        z[lag:] += kernel[lag] * acceleration[: len(x) - lag]
    return bounded_shift(z, limit)


def edge_projection(x, rest_u, rest_v, stiffness, compression):
    """Symmetric stretch corrections, with lower compression stiffness."""

    def step(edge, rest):
        length = edge.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        error = length - rest
        residual = error.clamp_min(0.0) + compression * error.clamp_max(0.0)
        return edge * (0.5 * stiffness * residual / length)

    u = step(x.roll(-1, 2) - x, rest_u)
    v = step(x[:, 1:] - x[:, :-1], rest_v)
    horiz = u - u.roll(1, 2)
    zero = torch.zeros_like(x[:, :1])
    vert = torch.cat((v, zero), 1) - torch.cat((zero, v), 1)
    return 0.5 * (horiz + vert)


def elastic_offsets(model, i, k):
    c, o = model.c, model.opts
    fps = model.track.get("fps", 30.0)
    base, n = model.sheet(slice(None), i, k)
    base = base + model.cage
    d = model.d[i][None, :, None, None]
    x = c.ux[k][None, None, :, None]
    z = c.uz[k][None, None, :, None]
    radius = c.radius[i][None, :, None, None]
    depth = c.depth[i][None, :, None, None] * o.depth
    h = c.height[i][None, :, None, None].expand_as(radius * x)
    rest = torch.cat((radius * x, h, depth * z), -1)
    free = smoothstep((d - 0.08) / 0.86) * (0.58 + 0.42 * (1.0 - x.square()))
    if hasattr(model, "signal"):
        free = free * (0.22 + 0.78 * model.signal[:, None, None, None])
    # Avoid pulling a panel away from the contacts supporting the feet.
    extra = spring_response(base, fps, o.frequency, o.damping, o.amplitude)
    extra *= free * o.inertia
    # Tangential relaxation carries texture without adding energy at seams.
    extra = relax(extra, 2)
    down = model.down * o.weight * free * (1.0 - x.square())
    moving = base + extra + down
    u_len = (rest.roll(-1, 2) - rest).norm(dim=-1, keepdim=True)
    v_len = (rest[:, 1:] - rest[:, :-1]).norm(dim=-1, keepdim=True)
    # Preserve a broad stride even beyond the width of the static skirt.
    # Limit edge shortening relative to the posed target to avoid collapse.
    up = (base.roll(-1, 2) - base).norm(dim=-1, keepdim=True)
    vp = (base[:, 1:] - base[:, :-1]).norm(dim=-1, keepdim=True)
    su = (u_len * (1.0 + o.allowance)).clamp_min(0.81 * up).clamp_max(1.18 * up)
    sv = (v_len * (1.0 + o.allowance)).clamp_min(0.86 * vp).clamp_max(1.14 * vp)
    y = moving
    for it in range(o.iterations):
        offset = edge_projection(y, su, sv, o.stiffness, 0.32)
        # Bending penalty and a soft pin to the moving guide.
        bending = relax(y, 1) - y
        y = y + offset + o.bending * bending
        if it in (o.iterations // 2, o.iterations - 1):
            y = y + 0.48 * contact_offset(y, n, model.joints, o.clearance)
        y = moving + bounded_shift((y - moving) * (0.65 + 0.30 * free), 0.036)
    p = extra + down + (y - moving) * smoothstep((d - 0.04) / 0.35)
    return bounded_shift(p, o.amplitude + 0.012)


def simulate(model):
    c = model.c
    _, nh, nw, _ = model.cage.shape
    i = torch.linspace(0, len(c.height) - 1, nh, device=c.height.device).round().long()
    k = (torch.arange(nw, device=i.device) * (len(c.ux) / nw)).round().long() % len(c.ux)
    return elastic_offsets(model, i, k)
