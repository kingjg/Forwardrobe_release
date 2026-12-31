"""Offline pose-only scheduling for the articulated 3D surface."""

from dataclasses import fields

import torch

from .adaptive import AdaptiveOptions
from .geometry import guide_legs, skirt_length
from .pattern import smoothstep


def relative_extension(rails, rest, length):
    """Robust typical high extension, normalized by resting skirt length."""
    if length <= 0.0:
        raise ValueError("Length must be positive")
    span = (rails[:, :, 1] - rails[:, :, 0]).norm(dim=-1) * 0.5
    ref = (rest[:, 1] - rest[:, 0]).norm(dim=-1) * 0.5
    stretch = (span - ref).amax(1).clamp_min(0.0) / length
    return torch.quantile(stretch, 0.88)


def intensity(a, m):
    if not a["init"].get("use_seam_close"):
        return 0.0
    length = skirt_length(a)
    if not length:
        return 0.0
    h = torch.linspace(0.01, length, 48, device=a["joints"].device)
    rest = guide_legs(a, a["joints"][None], h)[0]
    rails = guide_legs(a, m["j3d"], h)
    motion = relative_extension(rails, rest, length)
    return float(smoothstep((motion - 0.115) / 0.155))


def mix_options(low, high, amount):
    """Interpolate scalars before surface fitting, keeping one chart per clip."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("Mixture must be in [0,1]")
    if amount == 0.0:
        return low
    if amount == 1.0:
        return high
    out = {}
    for field in fields(AdaptiveOptions):
        a, b = getattr(low, field.name), getattr(high, field.name)
        if isinstance(a, bool):
            if a != b:
                raise ValueError(f"Incompatible switches: {field.name}")
            out[field.name] = a
        elif field.name in ("hold", "iterations"):
            out[field.name] = round((1.0 - amount) * a + amount * b)
        else:
            out[field.name] = (1.0 - amount) * a + amount * b
    return AdaptiveOptions(**out)


def schedule(plan, amount):
    return mix_options(AdaptiveOptions(**plan["low"]), AdaptiveOptions(**plan["high"]), amount)
