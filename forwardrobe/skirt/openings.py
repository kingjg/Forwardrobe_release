"""Conservative treatment of a real thigh slit seen in the source photograph."""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .drape import smooth_ring_rows, time_filter


def exclude_exposure(slit, scale):
    """Reject shaded skin at a slit tip from the RGB atlas, not the aperture.

    The semantic parser often misses the tip of a dark slit. Extend the sampling
    exclusion mostly along the vertical direction. Neither the actual segment
    nor the rendering mask is dilated.
    """
    if not slit.any():
        return slit
    dx = max(3, round(0.018 / scale))
    dy = max(5, round(0.071 / scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dx + 1, 2 * dy + 1))
    return cv2.dilate(slit.astype(np.uint8), kernel).astype(bool)


class ArticulatedOpening:
    """Carry a photographed side slit toward the corresponding thigh under strain.

    Express the opening on a periodic ring. Move it in angle, independently
    for each row, using the closest leg rail in the cloth frame. Width is set
    by the opening in the source and is not enlarged to hide contact errors.
    """

    def __init__(self, model, aperture=None):
        c = model.c
        o = model.opts
        _h, w = c.opening.shape
        self.ids = torch.arange(w, device=c.ux.device)[None]
        self.mm = w / (2.0 * math.pi)
        self.base = c.opening if aperture is None else aperture
        self.opaque = o.opacity * model.fade[:, None]
        self.enable = o.slit
        s = (self.base * c.ux).sum() / self.base.sum().clamp_min(1)
        side = int(float(s) > 0.0)
        rel = model.rails[:, :, side] - model.c0
        x = (rel * model.bx).sum(-1).abs()
        a = (model.ax * model.bx).sum(-1).abs()
        gap = (model.delta * model.bx).sum(-1).abs()
        # Invert the monotone cubic used to distribute the medial stretch.
        u = (x / (a + gap).clamp_min(0.03)).clamp(0.04, 0.93)
        for _ in range(3):
            shape = u + o.shoulder * u * (1.0 - u.square())
            df = a + gap * (1.0 + o.shoulder * (1.0 - 3.0 * u.square()))
            u = (u + (x - a * u - gap * shape) / df.clamp_min(0.02)).clamp(0.04, 0.93)
        desired = (torch.asin(u) - torch.asin(s.abs().clamp_max(0.93))).clamp(-0.06, 0.57)
        angle = desired * s.sign() * model.signal[:, None] * o.follow_slit
        angle = smooth_ring_rows(angle[:, :, None], c.height, 0.068)
        self.offset = time_filter(angle, 1.28)[:, :, 0]
        if o.soften_slit:
            # A very narrow smooth transition at a jagged parser boundary.
            a = F.pad(self.base[None, None], (1, 1, 1, 1), mode="circular")
            self.base = torch.lerp(self.base, F.avg_pool2d(a, 3, 1)[0, 0], o.soften_slit)

    def alpha(self, t):
        q = self.ids - self.offset[t, :, None] * self.mm
        i = q.floor().long()
        w = self.base.shape[1]
        left = self.base.gather(1, i % w)
        right = self.base.gather(1, (i + 1) % w)
        amount = torch.lerp(left, right, q - i)
        return (self.opaque * (1.0 - amount * self.enable)).flatten()


def front_rise(lab, py, bot, center, width):
    """Estimate a high-low hem only if *both* legs reach the lower edge.

    Return pixels. A high side slit showing one thigh must not shorten the
    other panel. Require consecutive leg evidence under a raised front arc.
    """
    h, w = lab.shape
    length = bot - py
    y0 = max(0, round(bot - 0.36 * length))
    y1 = min(h, round(bot + 0.045 * length))
    if y1 - y0 < 16:
        return 0.0
    mid = round(bot - 0.10 * length)
    columns = np.arange(w)
    inside = np.abs(columns - center[mid]) < 0.88 * width[mid]
    sizes = []
    for k in (12, 13):
        part = (lab[y0:y1] == k) & inside[None]
        hit = part.sum(0) > 0.077 * length
        bottom = part[max(0, round(bot - 0.035 * length) - y0) :].sum(0)
        hit &= bottom > max(2, 0.017 * length)
        if hit.sum() < max(6, 0.085 * width[mid]):
            return 0.0
        height = bot - y0 - part[:, hit].argmax(0)
        sizes.append(float(np.median(height)))
    if (
        min(sizes) < 0.078 * length
        or max(sizes) > 0.34 * length
        or abs(sizes[0] - sizes[1]) > 0.12 * length
    ):
        return 0.0
    return float(np.clip(np.mean(sizes), 0, 0.30 * length))


def bridge_exposure(tex, avoid, scale):
    """Interpolate adjacent cloth tones across a known occlusion in the UV source.

    This runs once. Use left and right samples in the same row to avoid
    introducing another fold when the actual slit is moved with the thigh.
    """
    if not avoid.any():
        return tex
    from scipy.ndimage import gaussian_filter, maximum_filter1d

    radius = max(3, round(0.015 / scale))
    broad = maximum_filter1d(avoid.astype(np.uint8), radius * 2 + 1, axis=1) > 0.5
    alpha = gaussian_filter(broad.astype(np.float32), sigma=max(1.0, radius * 0.50))
    out = tex.copy()
    for y in np.flatnonzero(broad.any(1)):
        cols = np.flatnonzero(broad[y])
        x0 = max(0, int(cols[0]) - 2)
        x1 = min(len(broad[y]) - 1, int(cols[-1]) + 2)
        before = np.median(tex[y, max(0, x0 - 4) : x0 + 1], 0)
        after = np.median(tex[y, x1 : x1 + 5], 0)
        along = np.linspace(0.0, 1.0, x1 - x0 + 1)[:, None]
        estimate = before * (1.0 - along) + after * along
        amount = alpha[y, x0 : x1 + 1, None]
        out[y, x0 : x1 + 1] = (1.0 - amount) * tex[y, x0 : x1 + 1] + amount * estimate
    return out
