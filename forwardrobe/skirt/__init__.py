"""Optional continuous Gaussian surface for a skirt or dress."""

import math

import torch

from ..data import ROOT, read_json
from ..render import posed_joints


@torch.inference_mode()
def build_surface(folder, avatar, track, fps, *, color=None):
    """Fit from the source view. An unsuitable garment keeps the usual playback path."""
    info = read_json(folder / "init.json")
    if not info["use_seam_close"]:
        return None

    from .adaptive import Adaptive
    from .hem import HemOptions
    from .pattern import profile
    from .tailoring import intensity, schedule

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("The motion frame rate must be positive")
    a = dict(avatar, init=info, source_dir=folder)
    if (a["cloth"] & ~a["protected"] & (a["opacity"][:, 0] > 0.20)).sum() < 50:
        return None
    m = dict(track, fps=fps, j3d=posed_joints(a, track))
    settings = read_json(ROOT / "configs/skirt.json")
    options = schedule(settings, intensity(a, m))
    chart = profile(a, options.pitch, options.weave)
    if chart is None:
        return None
    layer = Adaptive(a, m, chart, options, HemOptions(**settings["hem"]))
    if color is not None:
        rgb = layer.initial_color
        tint = rgb.new_tensor(list(bytes.fromhex(color.lstrip("#")))) / 255
        luma = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
        ref = luma.median().clamp_min(0.05)
        layer.initial_color = (tint * (luma[..., None] / ref).clamp(0, 3)).clamp(0, 1)
        layer.pose_color = layer.initial_color
    return layer
