"""Image and point losses for one posed avatar at the center of a motion window."""

import lpips
import torch
from torch import nn
from torch.nn import functional as F


def average(values, mask):
    weights = mask.expand_as(values).to(values)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def gradient(rgb):
    dx = torch.diff(rgb, dim=-1, append=rgb[..., -1:])
    dy = torch.diff(rgb, dim=-2, append=rgb[..., -1:, :])
    return (dx.square() + dy.square() + 1e-8).sqrt()


def luma(rgb):
    return (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)


def smooth_error(x, y):
    return F.smooth_l1_loss(x, y, reduction="none")


def point_losses(out):
    cloth = out["cloth_point_mask"][0]
    neighbors = out["knn_index"][0]
    pairs = cloth[:, None] & cloth[neighbors]
    color = out["static_albedo_delta"][0]
    losses = {
        "static_sh_anchor": average(color.square().mean(-1), cloth),
        "static_sh_smoothness": average(
            (color[:, None] - color[neighbors]).square().mean(-1), pairs
        ),
    }
    if "curr_offset_xyz" not in out:
        return losses
    delta = out["curr_offset_xyz"][0]
    adjacent = delta[neighbors]
    mean = (adjacent * pairs[..., None]).sum(1) / pairs.sum(1, keepdim=True).clamp_min(1)
    initial = out["base_garment_points_world"][0]
    current = out["garment_points_world"][0]
    inward = (initial[:, 0].abs() - current[:, 0].abs()).relu()

    def lengths(x):
        return (x[:, None] - x[neighbors]).norm(dim=-1)

    losses.update(
        canonical_offset_anchor=average(delta.square().sum(-1), cloth),
        laplacian=average((delta - mean).square().sum(-1), cloth),
        spring=average((delta[:, None] - adjacent).square().sum(-1), pairs),
        edge=average((lengths(current) - lengths(initial)).abs(), pairs),
        skinning_anchor=average(out["skinning_residual_logits"][0].square().mean(-1), cloth),
        outer_boundary=average(smooth_error(inward, torch.zeros_like(inward)), out["outer"]),
    )
    if "prev_offset_xyz" in out:
        accel = out["next_offset_xyz"][0] - 2 * delta + out["prev_offset_xyz"][0]
        shadow = (
            out["next_shadow_strength"] - 2 * out["shadow_strength"] + out["prev_shadow_strength"]
        )
        losses.update(
            temporal_acceleration=average(accel.square().sum(-1), cloth),
            shading_temporal=average(shadow[0, :, 0].square(), cloth),
        )
    return losses


class Objective(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = {name.removesuffix("_weight"): v for name, v in weights.items()}
        self.perceptual = lpips.LPIPS(net="vgg", verbose=False).requires_grad_(False).eval()

    def forward(self, out, target, mask, foreground, anchor):
        pred = out["pred_rgb"]
        mask = mask * (mask.sum() >= 16)
        error = (pred - target).abs()
        residual = (pred - anchor.detach()).abs()
        pred_grad, true_grad = gradient(pred), gradient(target)

        def perceptual(x, y):
            return self.perceptual(x, y, normalize=True).mean()

        losses = {
            "full_rgb": error.mean(),
            "foreground_rgb": average(error, foreground),
            "garment_rgb": average(error, mask),
            "garment_gradient": average((pred_grad - true_grad).abs(), mask),
            "full_lpips": perceptual(pred, target),
            "garment_lpips": perceptual(pred * mask + (1 - mask), target * mask + (1 - mask)),
            "silhouette": F.l1_loss(out["comp_mask"].clamp(0, 1), foreground),
            "nongarment_base_anchor": average(residual, foreground * (1 - mask)),
            "garment_base_preservation": average(residual, mask),
        }
        losses.update(point_losses(out))
        if "comp_rgb_shading" in out:
            base = out["pred_rgb_base_color"].detach()
            texture = true_grad.mean(1, keepdim=True) + gradient(base).mean(1, keepdim=True)
            luminance = luma(base)
            use = mask * (luminance > 0.05) * (texture < 0.10)
            ratio = (luma(target) / luminance.clamp_min(0.05)).clamp(0.55, 1.0)
            gain = luma(out["comp_rgb_shading"]).clamp(0, 1)
            losses["dynamic_shading"] = average(smooth_error(gain, ratio), use)
        total = sum(self.weights[key] * term for key, term in losses.items())
        return total, losses
