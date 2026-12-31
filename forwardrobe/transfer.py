"""Motion-transfer diagnostics based on fixed skeletal probes and alpha silhouettes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ROOT, common, read_json, selected, write_json
from .evaluate import Scene
from .inference import model, parse_render_args
from .rim import RimProbe
from .seam import hem_support
from .skirt.geometry import guide_legs, skirt_length
from .temporal import erode, hem_trace


def projected_probe(a, m, K, side, length=None):
    """Fixed metric lattice inside the inter-leg area, independent of the prediction."""
    length = length if length is not None else skirt_length(a)
    h = torch.linspace(0.40, 0.89, 64, device=K.device) * length
    u = torch.linspace(0.2, 0.8, 48, device=K.device)
    rails = guide_legs(a, m["j3d"], h)
    samples = torch.lerp(rails[:, :, 0, None], rails[:, :, 1, None], u[:, None])
    p = samples @ K.T
    return 2 * p[..., :2] / p[..., 2:].clamp_min(0.01) / side - 1


def avg(x, mask):
    return torch.where(mask, x, 0).sum() / mask.float().sum().clamp_min(1)


def band(rgb):
    # Full resolution luma band-pass. No filtering is applied to the delivered RGB.
    y = (rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722]))[None, None]
    z = F.avg_pool2d(y, 3, 1, 1)
    return (z - F.avg_pool2d(z, 7, 1, 3)).abs()[0, 0].clamp_max(0.12)


def inspect_render(rgb, sem, alpha, probe, level):
    """All fractions are in [0,1]. level is projected pelvis y in unscaled NDC."""
    h, _w = alpha.shape
    row = torch.arange(h, device=rgb.device)[:, None]
    x = F.grid_sample(
        torch.stack((alpha, sem))[None], probe[None], align_corners=False, mode="bilinear"
    )[0]
    below = row >= level * h + 0.065 * h
    tex = erode(sem > 0.96, 5) & below
    detail = band(rgb)
    scores = {
        "transmission": (1 - x[0]).mean(),
        "hole50": (x[0] < 0.50).float().mean(),
        "hole95": (x[0] < 0.95).float().mean(),
        "leg_show": (x[1] < 0.50).float().mean(),
        "detail": avg(detail, tex),
        "area": ((sem > 0.5) & below).float().mean(),
        "border": torch.stack(
            [alpha[0].max(), alpha[-1].max(), alpha[:, 0].max(), alpha[:, -1].max()]
        ).amax(),
    }
    return scores


def silhouette_batch(batch, levels):
    """Find large disconnected islands and quantify sub-cm silhouette burrs.

    At 512px a 32-pixel component is ~0.012% of the image. Use all foreground
    alpha for components, not RGB (white fabric) or skin-parsing categories.
    """
    import cv2
    import numpy as np

    a = F.interpolate(torch.stack(batch)[:, None], (512, 512), mode="bilinear", align_corners=False)
    seg = (a[:, 0] > 0.5).byte().cpu().numpy()
    levels = (torch.stack(levels) * 512).int().cpu().numpy()
    op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k = np.ones((3, 3), np.uint8)
    out = []
    for b, pelvis in zip(seg, levels):
        n, _cc, stats, centers = cv2.connectedComponentsWithStats(b, connectivity=8)
        lo = max(0, pelvis + 18)
        extra = 0.0
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA].copy()
            areas[areas.argmax()] = 0
            extra = float(areas[(centers[1:, 1] > lo) & (areas >= 32)].sum())
        scar = cv2.morphologyEx(b, cv2.MORPH_CLOSE, op)
        scar = cv2.morphologyEx(scar, cv2.MORPH_OPEN, op)
        perim = max(1, int(cv2.morphologyEx(b, cv2.MORPH_GRADIENT, k)[lo:].sum()))
        rough = float((scar[lo:] != b[lo:]).sum() / perim)
        out.append((float(extra > 0), extra, rough))
    return a.new_tensor(out)


def track(scene, name, side):
    m = scene.m
    K = m["K"].new_tensor(read_json(ROOT / "configs/cameras.json")[name]).reshape(3, 3)
    K[:2] *= side
    # Compute all sample locations from the undeformed LHM body.
    x = m["j3d"] @ K.T
    xy = x[..., :2] / x[..., 2:].clamp_min(0.01) / side
    levels = xy[:, 0, 1]
    a = scene.avatar
    length = None
    if scene.vlm["use_seam_close"]:
        h, _ = hem_support(a, a["query_points"] + a["offset_xyz"], a["cloth"], a["joints"][0, 1])
        if h is not None:
            length = float((a["joints"][0, 1] - h).clamp(0.22, 0.98))
    probe = projected_probe(a, m, K, side, length or 0.35)
    # Test the bottom 20% of the actual neutral garment separately. A spread-pose
    # Y extent underestimates its length because the native legs are abducted.
    neutral_length = None
    if length is not None:
        keep = dict(a, centers=a["query_points"] + a["offset_xyz"], weights=a["skinning_weights"])
        _, keep["protected"] = hem_support(
            keep, keep["centers"], keep["cloth"], keep["joints"][0, 1]
        )
        neutral_length = skirt_length(keep)
    h = torch.linspace(0.775, 0.975, 36, device=K.device) * (neutral_length or 0.35)
    rails = guide_legs(a, m["j3d"], h)
    u = torch.linspace(0.23, 0.77, 40, device=K.device)
    q = torch.lerp(rails[:, :, 0, None], rails[:, :, 1, None], u[:, None]) @ K.T
    tip = 2 * q[..., :2] / q[..., 2:].clamp_min(0.01) / side - 1
    tip_inside = tip.abs().amax(dim=(1, 2, 3)) < 1.0
    spread = (probe[:, -1, -1, 0] - probe[:, -1, 0, 0]).abs() / 1.2
    valid = probe.abs().amax(dim=(1, 2, 3)) < 1.0
    indices = list(range(m["count"]))
    models = scene.methods
    values = []
    traces = []
    oks = []
    chunks = []
    images = []
    pelvis = []
    edges = []
    local = []
    rim = None
    if scene.layer is not None:
        rim = RimProbe(a, m["j3d"], scene.layer.c.length, K, side)
    for t in indices:
        grid = rim.grid(t) if rim is not None else None
        scores = []
        heights = []
        flags = []
        for method, b in scene.at(t):
            rgb, sem, alpha = b.render(K, side)
            if rim is not None:
                local.append(rim.sample(alpha, sem, grid))
            s = inspect_render(rgb, sem, alpha, probe[t], levels[t])
            tip_sample = F.grid_sample(
                torch.stack((alpha, sem))[None], tip[t : t + 1], align_corners=False
            )[0]
            s.update(
                hem_gap=(tip_sample[0] < 0.5).float().mean(),
                hem_uncovered=(tip_sample[1] < 0.5).float().mean(),
                hem_transmission=(1 - tip_sample[0]).mean(),
            )
            scores.append(torch.stack(list(s.values())))
            h, ok = hem_trace(sem > 0.5, levels[t])
            heights.append(h)
            flags.append(ok)
            images.append(alpha)
            pelvis.append(levels[t])
        traces.append(torch.stack(heights))
        oks.append(torch.stack(flags).all())
        values.append(torch.stack(scores))
        if len(images) >= 60 or t == indices[-1]:
            chunks.append(silhouette_batch(images, pelvis))
            if rim is not None:
                edges.append(rim.measure(local))
                local.clear()
            images = []
            pelvis = []
    data = (
        torch.cat([torch.stack(values), torch.cat(chunks).view(len(indices), len(models), 3)], -1)
        .cpu()
        .numpy()
    )
    names = [*s, "detached_freq", "detached_pixels", "roughness"]
    if rim is not None:
        names.extend(["rim_pixels", "rim_rate", "rim_cloth_pixels", "rim_cloth_rate"])
        local_scores = torch.cat(edges).reshape(len(indices), len(models), 4).cpu().numpy()
        data = np.concatenate((data, local_scores), axis=-1)
    traces = torch.stack(traces).cpu().numpy()
    ok = torch.stack(oks).cpu().numpy()
    j = ok[2:] & ok[1:-1] & ok[:-2]
    valid = valid[indices].cpu().numpy()
    tip_valid = valid & tip_inside[indices].cpu().numpy()
    spread = spread[indices].cpu().numpy()
    wide = valid & (spread >= np.quantile(spread[valid], 0.75)) if valid.any() else valid
    result = {}
    for i, method_name in enumerate(models):
        d = {}
        for k, metric in enumerate(names):
            endpoint = metric.startswith("hem_")
            probe_measure = endpoint or metric in ("transmission", "hole50", "hole95", "leg_show")
            if probe_measure and length is None:
                continue
            take = (
                tip_valid
                if endpoint
                else valid
                if probe_measure
                else np.ones(len(indices), dtype=bool)
            )
            if take.any():
                d[metric] = float(data[take, i, k].mean())
            if (wide & take).any() and probe_measure:
                d[metric + "_wide"] = float(data[wide & take, i, k].mean())
        if j.any():
            d["hem_acceleration"] = float(np.abs(np.diff(traces[:, i], n=2, axis=0)[j]).mean())
        result[method_name] = d
    return {
        "frames": len(indices),
        "reference_length": length,
        "neutral_length": neutral_length,
        "usable_hem_frames": int(tip_valid.sum()),
        "valid_probe_frames": int(valid.sum()),
        "wide_frames": int(wide.sum()),
        "span_p75": float(np.quantile(spread, 0.75)),
        "common_acceleration_frames": int(j.sum()),
        "values": result,
    }


@torch.inference_mode()
def evaluate(args):
    net = model(args.checkpoint) if args.dynamic else None
    selected_ids = read_json(ROOT / "configs/transfer.json")
    for row in selected(args):
        sid = row["id"]
        if args.protocol and sid not in selected_ids:
            continue
        for drive in args.drives:
            scene = Scene(
                args.run / sid,
                row,
                net,
                args.motions / drive / "motion.pt",
                skirt_surface=args.skirt_surface,
            )
            result = track(scene, drive, args.size)
            if args.skirt_surface:
                result["surface_fitted"] = scene.layer is not None
            result.update(id=sid, drive=drive, category=selected_ids.get(sid))
            write_json(args.output / drive / (sid + ".json"), result)
            print(sid, drive, result["frames"], flush=True)


if __name__ == "__main__":
    p = common(argparse.ArgumentParser(description=__doc__))
    p.set_defaults(split="test")
    p.add_argument("--motions", type=Path, default=ROOT / "data/lhm_motion")
    p.add_argument("--drives", nargs="+", default=list(read_json(ROOT / "configs/cameras.json")))
    p.add_argument(
        "--protocol", action="store_true", help="Use only the prespecified transfer subset"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=512)
    evaluate(parse_render_args(p))
