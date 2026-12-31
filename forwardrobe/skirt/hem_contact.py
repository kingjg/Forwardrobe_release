"""Contact-aware hem and a compact inner cuff for exposed-leg transitions."""

import torch
import torch.nn.functional as F

from .geometry import neutral
from .pattern import smoothstep


def settle_hem(model, t, p):
    """Resist upward drift of a hem over the supporting leg during a knee lift.

    Work in the original camera gravity frame (positive Y down). A broad
    constraint in material coordinates lets the raised side slide freely.
    """
    c = model.c
    o = model.opts
    phase = model.d[:, None]
    u = c.ux[None]
    rails = model.rails[t]
    y = rails[:, :, 1]
    lower = torch.maximum(y[:, 0], y[:, 1])[:, None]
    height = (y[:, 1] - y[:, 0])[:, None]
    # Use measured rail positions rather than the temporally averaged controls.
    # The force grows over the lower 40% to avoid a hard line across the dress.
    gate = smoothstep((phase - 0.50) / 0.49)
    bend = smoothstep((height.abs() - 0.035) / 0.17)
    left = 0.5 + 0.5 * torch.tanh(height / 0.070)
    near = smoothstep(((2 * left - 1) * u + 0.035) / 0.70)
    bearing = torch.lerp(0.25 * torch.ones_like(near), near, bend)
    target = lower + o.overhang
    dist = 0.011 * F.softplus((target - p[:, :, 1]) / 0.011)
    pull = gate * bearing * o.cuff
    # Displacement saturates before the mesh can be dragged under a foot.
    amount = 0.152 * torch.tanh(dist / 0.152) * pull
    return p + amount[..., None] * model.down


class Lining:
    """Compress a subset of original exterior splats around each leg.

    These are genuine posed garment points, used behind the surface through
    the transition to the LHM legs. Neither exposed skin nor footwear is
    recolored. The medial splats that had inflated footprints are excluded.
    """

    def __init__(self, a, c, opts):
        x = neutral(a)
        h = a["joints"][0, 1] - x[:, 1]
        d = h / c.length
        shape = a["cloth"] & ~a["protected"] & (d > 0.48) & (a["strength"] < 0.08)
        self.idx = torch.where(shape)[0]
        self.side = (a["query_points"][self.idx, 0] > 0).long()
        ht = h[self.idx]
        self.row = (ht * (len(c.height) - 1) / c.length).round().long().clamp(0, len(c.height) - 1)
        self.weight = smoothstep((d[self.idx] - 0.48) / 0.28) * opts.lining
        # On high-low cuts keep the lining inside the visible raised front.
        if c.rise_m > 0.0 and getattr(opts, "inner_rise", 0.0):
            guard = smoothstep((d[self.idx] - (0.94 - c.rise_m / c.length)) / 0.14)
            self.weight *= 1.0 - guard * opts.inner_rise
        self.shrink = opts.shrink
        self.band = opts.band

    def base(self, b, model, t, retain, surface):
        i = self.idx
        bone = model.rails[t, self.row, self.side]
        d = b.xyz[i] - bone
        # A radial taper prevents skinning outliers from floating at the cuff.
        length = d.norm(dim=-1, keepdim=True)
        r = self.shrink * self.band * torch.tanh(length / self.band)
        pos = bone + d * (r / length.clamp_min(1.0e-6))
        # Keep the original orientation with a small isotropic thickness along
        # the support surface, limiting residual fringes on the silhouette.
        amount = model.signal[t]
        pos = torch.lerp(b.xyz[i], pos, amount)
        alpha = torch.maximum(retain[i], self.weight * amount)
        opacity = b.opacity * retain.index_copy(0, i, alpha)
        pos = model.edge.lining(model, t, surface, pos, bone)
        xyz = b.xyz.index_copy(0, i, pos)
        cov = b.covariance()
        c0 = cov[i]
        radius = c0.diagonal(dim1=1, dim2=2).sum(-1)
        factor = (0.00042 / radius.clamp_min(1e-9)).clamp_max(1.0)
        eye = torch.eye(3, device=c0.device)
        local = c0 * factor[:, None, None] + 0.000012 * eye
        local = torch.lerp(c0, local, amount)
        cov = cov.index_copy(0, i, local)
        return xyz, cov, opacity


def free_edge(model, t, positions):
    """Permit a smooth suspended arc between two leg supports.

    Use the actual gap to estimate tension. The ankle on the grounded side
    provides a soft floor for the downward displacement. A small component
    follows the existing material pleats, preserving their phase in time.
    """
    c, o = model.c, model.opts
    u = c.ux[None]
    z = c.uz[None]
    h = smoothstep((model.d[:, None] - 0.52) / 0.48)
    medial = (1.0 - u.square()).clamp_min(0.0)
    taut = model.taut[t]
    load = model.signal[t]
    length = min(c.length / 0.80, 1.10)
    sag = o.sag * medial * (1.0 - 0.44 * taut)
    if c.rise_m > 0.0:
        # Radiate the photographed front rise into the sides. The rear panel
        # hangs lower in a wide step even if the front has a substantial cut.
        sag = sag + o.train * c.rise_m * ((1.0 - z) * 0.42 + 0.62 * u.square())
    available = model.joints[t, [7, 8], 1].max() + 0.058 - positions[:, :, 1]
    room = 0.007 * F.softplus(available / 0.007)
    down = room * torch.tanh(sag * length / (room + 0.0001))
    wave = o.flute * model.pleats / max(0.001, o.folds)
    bias = h * load * (down + wave * (1.0 - 0.45 * taut))
    return positions + bias[:, :, None] * model.down
