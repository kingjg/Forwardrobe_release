"""Temporal errors on the original driving sequence. No predicted RGB enters the target."""

import numpy as np
import torch
from torch.nn import functional as F

from .data import frames
from .flow import Alignment
from .inference import camera
from .render import canvas


def hem_trace(visible, level, side=470):
    """Return a robust 17-sample hem profile measured in 470-canvas pixels.

    Use equal *area* quantiles across visible garment columns. Report the 98th
    vertical percentile of a narrow band near each column. A few specks have
    little influence, and no horizontal correspondences need to be tracked.
    """
    face = F.interpolate(visible[None, None].float(), (side, side), mode="area")[0, 0]
    y = torch.arange(side, device=face.device, dtype=face.dtype)
    face = face * ((y[:, None] / side) >= level + 0.065)
    cdf = face.sum(0).cumsum(0)
    prob = torch.linspace(0.1, 0.9, 17, device=face.device, dtype=face.dtype)
    col = torch.searchsorted(cdf, prob * cdf[-1]).clamp(0, side - 1)
    idx = (col[:, None] + torch.arange(-4, 5, device=col.device)).clamp(0, side - 1)
    bands = face[:, idx].sum(-1).T.contiguous()
    v = bands.cumsum(1)
    threshold = v[:, -1:] * 0.98
    end = torch.searchsorted(v, threshold).clamp(0, side - 1)
    c = v.gather(1, end)
    span = bands.gather(1, end).clamp_min(1.0e-7)
    hem = end + 1.0 - (c - threshold) / span
    return hem.flatten(), (cdf[-1] > 100) & (bands.sum(1) > 8).all()


def erode(x, r):
    return -F.max_pool2d(-x[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def area_iou(x, y):
    return (x & y).sum() / (x | y).sum().clamp_min(1)


def reference_trajectory(r, valid, method):
    data = {}
    for order, key in enumerate(("position_mae", "velocity_mae", "acceleration_mae")):
        error = r[:, method + 1] - r[:, 0]
        ok = valid.copy()
        for _ in range(order):
            error = np.diff(error, axis=0)
            ok = ok[1:] & ok[:-1]
        data[key] = float(np.abs(error[ok]).mean()) if ok.any() else None
    for lag in (8, 15):
        v = np.convolve(valid.astype(int), np.ones(lag + 1, dtype=int), mode="valid") == lag + 1
        delta = r[lag:] - r[:-lag]
        data[f"displacement_{lag}f_mae"] = (
            float(np.abs(delta[v, method + 1] - delta[v, 0]).mean())
            if len(valid) > lag and v.any()
            else None
        )
    return data


def sequence(scene, args):
    row = scene.row
    m = scene.m
    n = row["count"]
    side = args.size
    keys = scene.methods
    with np.load(scene.folder / "labels.npz") as source:
        labels = source["labels"]
    if len(labels) != n:
        raise ValueError("Mask length mismatch")
    K = camera(m, *labels.shape[1:], side)
    pelvic = m["j3d"][:, 0] @ K.T
    levels = pelvic[:, 1] / pelvic[:, 2] / side
    ys = torch.arange(side, device="cuda")[:, None] / side
    values = []
    profiles = []
    last = None
    flow = None
    if getattr(args, "flow", False):
        flow = Alignment(side)
        errors_flow = []
    metric_keys = ("garment_iou", "lower_iou", "uncovered", "delta_rgb")
    for t, img in frames(row, set(range(1, n))):
        level = levels[t]
        lab = torch.as_tensor(canvas(labels[t], side, True), device="cuda")
        target_rgb = canvas(img, side)
        gt = torch.as_tensor(target_rgb, device="cuda").float() / 255
        garment = (lab >= 4) & (lab <= 7)
        below = ys >= level + 0.065
        lower = garment & below
        core = erode(lower, 3)
        inner = erode(garment, 2)
        if flow is not None:
            flow.step(target_rgb, core)
            pair = [flow.support.sum()]
        hem, ok = hem_trace(lower, level)
        heights = [hem]
        errors = []
        prev = []
        shared = inner & last[0] if last is not None else torch.zeros_like(inner)
        for j, (key, pred) in enumerate(scene.at(t)):
            if key != keys[j]:
                raise ValueError("Different methods across frames")
            rgb, sem, alpha = pred.render(K, side)
            cloth = sem > 0.5
            h, usable = hem_trace(cloth, level)
            heights.append(h)
            ok = ok & usable
            residual = rgb - gt
            prev.append(residual)
            if flow is not None:
                pair.append(
                    flow.compare(residual, last[1][j])
                    if last is not None
                    else residual.new_zeros(())
                )
            delta = (
                ((residual - last[1][j]).abs().mean(-1) * shared).sum() / shared.sum().clamp_min(1)
                if last is not None
                else alpha.new_zeros(())
            )
            errors.extend(
                [
                    area_iou(cloth, garment),
                    area_iou(cloth & below, lower),
                    ((alpha < 0.5) & core).sum() / core.sum().clamp_min(1),
                    delta,
                ]
            )
        values.append(
            torch.stack(
                [
                    ok.float(),
                    (garment.sum() > 100).float(),
                    (lower.sum() > 100).float(),
                    (core.sum() > 16).float(),
                    (shared.sum() > 100).float(),
                    *errors,
                ]
            )
        )
        profiles.append(torch.stack(heights))
        if flow is not None:
            errors_flow.append(torch.stack(pair))
        last = (inner, prev)
    table = torch.stack(values).cpu().double().numpy()
    trajectory = torch.stack(profiles).cpu().double().numpy()
    assert len(table) == n - 1 and np.isfinite(table).all() and np.isfinite(trajectory).all()
    valid = table[:, 0].astype(bool)
    result = {}
    counts = {
        "position_mae": int(valid.sum()),
        "velocity_mae": int((valid[1:] & valid[:-1]).sum()),
        "acceleration_mae": int((valid[2:] & valid[1:-1] & valid[:-2]).sum()),
    }
    for j, key in enumerate(keys):
        metrics = reference_trajectory(trajectory, valid, j)
        for i, metric in enumerate(metric_keys):
            use = table[:, i + 1].astype(bool)
            counts[metric] = int(use.sum())
            metrics[metric] = (
                float(table[use, 5 + len(metric_keys) * j + i].mean()) if use.any() else None
            )
        result[key] = metrics
    if flow is not None:
        aligned = torch.stack(errors_flow).cpu().double().numpy()
        use = aligned[:, 0] >= 100
        counts["warp_error"] = int(use.sum())
        for j, key in enumerate(keys):
            result[key]["warp_error"] = float(aligned[use, j + 1].mean()) if use.any() else None
    return {"frames": n - 1, "common_valid": counts, "mean": result}
