"""Frame metrics on the same body-centered crop for each method."""

import torch
import torch.nn.functional as F

from .temporal import erode

RGB = ("psnr", "ssim", "lpips", "garment_psnr", "garment_ssim", "garment_lpips")
DETAIL = (
    "boundary_mae",
    "outside_mae",
    "interior_mae",
    "color_bias",
    "contrast_error",
    "fore_iou",
    "garment_iou",
    "mse_cloth",
    "mse_body",
    "mse_background",
    "background_alpha",
)


def ssim_map(x, y):
    """Wang et al. SSIM with an 11x11 Gaussian window, C1=.01^2 and C2=.03^2."""
    w = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    w = torch.softmax(-w.square() / (2 * 1.5**2), 0)
    kernel = (w[:, None] * w[None, :]).expand(3, 1, 11, 11).contiguous()
    moments = torch.cat([x, y, x * x, y * y, x * y])
    ux, uy, xx, yy, xy = F.conv2d(
        F.pad(moments, (5, 5, 5, 5), mode="reflect"), kernel, groups=3
    ).chunk(5)
    num = (2 * ux * uy + 0.01**2) * (2 * (xy - ux * uy) + 0.03**2)
    den = (ux.square() + uy.square() + 0.01**2) * (xx - ux.square() + yy - uy.square() + 0.03**2)
    return num / den


def metrics(pred, gt, garment, perceptual):
    x = pred.clamp(0, 1).permute(0, 3, 1, 2)
    y = gt.permute(2, 0, 1)[None].expand_as(x)
    mask = garment[None, None]
    if mask.sum() < 16:
        raise ValueError("Invalid target garment mask")
    ssim = ssim_map(x, y)
    sq = (x - y).square()

    def region_mean(v):
        return (v * mask).sum((1, 2, 3)) / (3 * mask.sum())

    lp = perceptual(
        torch.cat([x, x * mask + 1 - mask]), torch.cat([y, y * mask + 1 - mask]), normalize=True
    ).flatten()
    lp1, lp2 = lp.chunk(2)
    vals = torch.stack(
        [
            -10 * sq.mean((1, 2, 3)).clamp_min(1e-12).log10(),
            ssim.mean((1, 2, 3)),
            lp1,
            -10 * region_mean(sq).clamp_min(1e-12).log10(),
            region_mean(ssim),
            lp2,
        ],
        1,
    )
    if not torch.isfinite(vals).all():
        raise FloatingPointError("Non-finite metrics")
    return vals.cpu().tolist()


def detail(pred, sem, alpha, truth, mask, fg):
    mask = mask.bool()
    inner = erode(mask, 4)
    edge = (~erode(~mask, 4)) & (~inner)
    err = (pred - truth).abs().mean(-1)
    # Each component uses the full image denominator, so the three sum to full MSE.
    squared = (pred - truth).square().mean(-1)
    body = fg.bool() & ~mask
    background = ~fg.bool() & ~mask

    def avg(x, m):
        return (x * m).sum((-2, -1)) / m.sum().clamp_min(1)

    def iou(x, y):
        return (x & y).sum((-2, -1)) / (x | y).sum((-2, -1)).clamp_min(1)

    bias = (((pred - truth) * mask[..., None]).sum((1, 2)) / mask.sum().clamp_min(1)).abs().mean(-1)
    y = pred.mean(-1)
    g = truth.mean(-1)
    common = inner[1:] & inner[:-1]
    texture = avg((y[:, 1:] - y[:, :-1]).abs(), common)
    gt_texture = avg((g[1:] - g[:-1]).abs(), common)
    return (
        torch.stack(
            [
                avg(err, edge),
                avg(err, ~mask),
                avg(err, inner),
                bias,
                (texture - gt_texture).abs(),
                iou(alpha > 0.5, fg.bool()),
                iou(sem > 0.5, mask),
                (squared * mask).mean((1, 2)),
                (squared * body).mean((1, 2)),
                (squared * background).mean((1, 2)),
                (alpha * background).mean((1, 2)),
            ],
            1,
        )
        .cpu()
        .tolist()
    )
