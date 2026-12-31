"""Inference-time residual coefficients for the motion-conditioned Gaussian adapter."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .dynamic import project_frame


@dataclass(frozen=True)
class Coefficients:
    position: float = 1.0
    skin: float = 1.0
    color: float = 1.0
    shade: float = 1.0
    opacity: float = 1.0
    shape: float = 1.0
    boundary: float = 1.0

    def __post_init__(self):
        if any(not 0 <= v <= 2 for v in vars(self).values()):
            raise ValueError("Residual scales must be in [0, 2]")


def adjust(a, result, cfg):
    """Scale each residual in its native space before applying linear blend skinning."""
    attr, xyz, weights, color, gain, outputs = result
    if cfg.position != 1 or cfg.boundary != 1:
        delta = xyz - a["centers"]
        if cfg.boundary != 1:
            delta = torch.where(a["cloth"][:, None], delta, cfg.boundary * delta)
        xyz = a["centers"] + cfg.position * delta
    if cfg.skin != 1:
        ids = a["ids"]
        prior = a["weights"][ids].clamp_min(1e-8)
        correction = outputs["skinning_residual_logits"][0, ids]
        updated = torch.softmax(prior.log() + cfg.skin * correction, dim=-1)
        weights = a["weights"].index_copy(0, ids, updated)
    if cfg.shape != 1 or cfg.opacity != 1:
        attr = dict(attr)
        if cfg.shape != 1:
            attr["rotation"] = F.normalize(
                torch.lerp(a["rotation"], attr["rotation"], cfg.shape), dim=-1
            )
            attr["scaling"] = a["scaling"] * (attr["scaling"] / a["scaling"].clamp_min(1e-10)).pow(
                cfg.shape
            )
        if cfg.opacity != 1:
            attr["opacity"] = torch.lerp(a["opacity"], attr["opacity"], cfg.opacity).clamp(0, 1)
    if cfg.color != 1:
        color = torch.lerp(a["shs"][:, 0], color, cfg.color)
    if cfg.shade != 1:
        gain = gain.pow(cfg.shade).clamp(0.55, 1)
    return attr, xyz, weights, color, gain


def pose(a, m, t, result, cfg):
    attr, xyz, weights, color, gain = adjust(a, result, cfg)
    x, q = project_frame(attr, m, t, xyz, weights, attr["rotation"])
    return x, q, attr["scaling"], attr["opacity"].flatten(), color * gain
