"""Trilinear quadrature in the frozen LHM-1B skinning field."""

import torch
import torch.nn.functional as F
from pytorch3d.transforms import quaternion_to_matrix
from safetensors import safe_open

from .data import WEIGHTS


def field_grid(device="cuda"):
    with safe_open(WEIGHTS / "LHM-1B/model.safetensors", framework="pt") as f:
        field = f.get_tensor("renderer.smplx_model.voxel_ws")
        bounds = f.get_tensor("renderer.smplx_model.voxel_bbox")
    if (
        field.ndim != 4
        or field.size(0) != 55
        or bounds.shape != (3, 2)
        or (bounds.diff() <= 0).any()
    ):
        raise ValueError("Expected an SMPL-X field and x, y, z limits")
    return field[None].to(device, dtype=torch.float32), bounds.to(device, dtype=torch.float32)


def integrate(centers, scales, rotations, field, bounds, chunk=8192):
    """Average the center and two symmetric shells along the three Gaussian axes."""
    axes = torch.eye(3, device=centers.device, dtype=centers.dtype)
    shell = torch.stack((axes, -axes), 1).reshape(6, 3)
    offsets = torch.cat((centers.new_zeros((1, 3)), shell, 2 * shell))
    weights = centers.new_tensor([1.0] + [0.5] * 6 + [0.3] * 6)
    weights = weights / weights.sum()
    lo, hi = bounds.T
    parts, inside = [], []
    for x, s, q in zip(
        centers.split(chunk), scales.split(chunk), rotations.split(chunk), strict=True
    ):
        local = offsets * s[:, None]
        coordinates = x[:, None] + local @ quaternion_to_matrix(q).transpose(1, 2)
        grid = 2 * (coordinates - lo) / (hi - lo) - 1
        inside.append((grid.abs() <= 1).all(-1))
        values = F.grid_sample(
            field, grid[None, :, :, None], padding_mode="border", align_corners=True
        )
        samples = values[0, :, :, :, 0].permute(1, 2, 0).clamp_min(0)
        parts.append(F.normalize((samples * weights[None, :, None]).sum(1), p=1, dim=1, eps=1e-8))
    return torch.cat(parts), torch.cat(inside).float().mean()
