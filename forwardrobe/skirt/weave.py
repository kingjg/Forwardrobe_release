"""Material coordinates for high-contrast, near-vertical stripes."""

import math

import cv2
import numpy as np
import torch


def stripe_confidence(tex, mask):
    """Directional contrast and horizontal autocorrelation in the source image.

    A smooth velvet dress can have strong vertical shading. Require repeated
    local maxima at finite spacing too. The test only uses reliable cloth.
    """
    if mask.sum() < 1000:
        return 0.0
    grey = cv2.cvtColor(tex.astype("float32"), cv2.COLOR_RGB2GRAY)
    low = cv2.GaussianBlur(grey, (0, 0), 1.2)
    du, dv = np.gradient(low)
    strength = np.abs(dv[mask]).mean()
    ratio = strength / (np.abs(du[mask]).mean() + 1.0e-5)
    if strength < 0.0075 or ratio < 3.5:
        return 0.0
    high = low - cv2.GaussianBlur(grey, (0, 0), 6.0)
    autocorr = []
    for dx in range(3, 35):
        active = mask[:, dx:] & mask[:, :-dx]
        if active.sum() < 500:
            continue
        a, b = high[:, dx:][active], high[:, :-dx][active]
        autocorr.append(float(np.mean(a * b) / np.sqrt(1.0e-12 + np.mean(a * a) * np.mean(b * b))))
    if len(autocorr) < 5:
        return 0.0
    # A genuine repeat has a trough before its dominant secondary peak.
    corr = np.asarray(autocorr)
    peaks = np.where((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:]))[0] + 1
    score = max([0.0] + [min(corr[i], 0.58 * (corr[i] - corr[:i].min())) for i in peaks if i >= 3])

    def smooth(x):
        q = float(np.clip(x, 0, 1))
        return q * q * (3.0 - 2.0 * q)

    return (
        smooth((score - 0.13) / 0.16)
        * smooth((strength - 0.0075) / 0.004)
        * smooth((ratio - 3.5) / 1.85)
    )


def periodic_stripes(rgb, source, amount):
    """Continue the measured front swatch in the same direction around the skirt.

    Search only the central, unoccluded arc. Select the repeat length and cut
    by colour agreement in short overlapping strips. Match phase at both the
    side joins and the back, without using mirrored texture coordinates.
    """
    if source is None or not amount:
        return rgb
    level = stripe_confidence(source["tex"].cpu().numpy(), source["safe"].cpu().numpy() > 0.8)
    if level <= 0:
        return rgb
    width = rgb.shape[1]
    n = round(width / (2 * math.pi))
    tile = rgb[::3].cpu().numpy()
    best = None
    for repeats in (5, 6, 7):
        steps = width / repeats
        for period in range(round(steps * 0.88), round(steps * 1.11) + 1):
            for shift in range(-int(0.11 * n), int(0.11 * n) + 1, 2):
                left = shift - period // 2
                right = left + period
                if max(-left, right) > n * 0.71:
                    continue
                dx = np.arange(-3, 4)
                mismatch = float(
                    np.abs(tile[:, (dx + left) % width] - tile[:, (dx + right) % width]).mean()
                )
                energy = mismatch + 0.024 * abs(period / steps - 1.0) + 0.004 * abs(shift / n)
                item = (energy, repeats, left, period)
                if best is None or item < best:
                    best = item
    if best is None:
        return rgb
    _, repeat, left, period = best
    k = torch.arange(width, device=rgb.device, dtype=rgb.dtype)
    u = torch.remainder(k * (period * repeat / width) - left, period)

    def sample(x):
        idx = x.floor().long()
        return torch.lerp(rgb[:, idx % width], rgb[:, (idx + 1) % width], (x - idx)[None, :, None])

    primary = sample(u + left)
    seam = (1.0 - torch.minimum(u, period - u) / 3.0).clamp(0.0, 1.0)
    cross = sample(u + left + torch.where(u < period / 2, period, -period))
    chart = torch.lerp(primary, cross, (0.5 * seam)[None, :, None])
    return torch.lerp(rgb, chart, level * amount)
