"""Freeze upstream LHM-1B and export its native 40K Gaussians and SMPL-X rig."""

import argparse
from contextlib import chdir
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .data import VENDOR, WEIGHTS, common, read_json, selected

LHM = VENDOR / "LHM"


def backbone():
    # Python 3.12 / NumPy 1.26 compatibility for the FLAME chumpy pickle.
    import builtins
    import inspect

    with (
        patch.object(inspect, "getargspec", inspect.getfullargspec, create=True),
        patch.dict(
            np.__dict__,
            {k: getattr(builtins, k) for k in ("bool", "int", "float", "complex", "object", "str")}
            | {"unicode": str},
        ),
    ):
        import chumpy  # noqa: F401
    from accelerate import PartialState
    from LHM.models.encoders.dinov2_fusion_wrapper import Dinov2FusionWrapper
    from LHM.models.modeling_human_lrm import ModelHumanLRMSapdinoBodyHeadSD3_5

    PartialState()
    model_dir = WEIGHTS / "LHM-1B"
    config = read_json(model_dir / "config.json")
    # ArcFace is training-only. Use the actual face crop without external GFPGAN enhancement.
    config.update(use_face_id=False, facesr=False, tf_grad_ckpt=False, encoder_grad_ckpt=False)
    # The LHM safetensors already contains the complete DINOv2 encoder.
    orig = Dinov2FusionWrapper._build_dinov2

    def embedded(name, modulation_dim=None):
        return orig(name, modulation_dim=modulation_dim, pretrained=False)

    with chdir(LHM), patch.object(Dinov2FusionWrapper, "_build_dinov2", staticmethod(embedded)):
        model = ModelHumanLRMSapdinoBodyHeadSD3_5(**config)
    state = load_file(model_dir / "model.safetensors", device="cpu")
    missing, extra = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("fine_encoder.")]
    if missing or extra:
        raise ValueError(f"LHM state mismatch: {missing[:10]}, {extra[:10]}")
    model.eval()
    return model.cuda().requires_grad_(False)


def crop_input(folder):
    rgb = np.asarray(Image.open(folder / "source.png").convert("RGB")).copy()
    seg = np.asarray(Image.open(folder / "frames/0.png"))
    rgb[seg == 0] = 255
    y, x = np.nonzero(seg)
    x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
    body = rgb[y0:y1, x0:x1]
    size = max(body.shape[:2])
    body = cv2.resize(
        body,
        (round(1024 * body.shape[1] / size), round(1024 * body.shape[0] / size)),
        interpolation=cv2.INTER_CUBIC,
    )
    hy, hx = np.nonzero((seg == 3) | (seg == 4))
    if len(hx):
        cx, cy = (hx.min() + hx.max()) / 2, (hy.min() + hy.max()) / 2
        half = max(np.ptp(hx), np.ptp(hy)) * 0.57
    else:
        cx, cy, half = (x0 + x1) / 2, y0 + size * 0.08, size * 0.09
    head = rgb[
        max(0, int(cy - half)) : int(cy + half) + 1, max(0, int(cx - half)) : int(cx + half) + 1
    ]

    def tensor(x):
        return torch.as_tensor(x, device="cuda").permute(2, 0, 1).float()[None, None] / 255.0

    return tensor(body), tensor(cv2.resize(head, (112, 112)))


@torch.no_grad()
def export(model, folder):
    body, head = crop_input(folder)
    motion = torch.load(folder / "motion.pt", map_location="cpu", weights_only=True)
    beta = motion["betas"][None].cuda()
    with chdir(LHM), torch.autocast("cuda", dtype=torch.bfloat16):
        out, query, neutral = model.infer_single_view(
            body, head, None, None, None, None, None, {"betas": beta}
        )
    rig = model.renderer.smplx_model
    a = {
        k: out[0][k].float().cpu() for k in ("offset_xyz", "scaling", "rotation", "opacity", "shs")
    }
    a.update(
        query_points=query[0].cpu().float(),
        use_rgb=True,
        transform_mat_neutral_pose=neutral[0].float().cpu(),
        skinning_weights=rig.skinning_weight.cpu().float(),
        shape_offset=(rig.shape_dirs @ beta[0]).float().cpu(),
        joints=rig.get_zero_pose_human(beta, beta.device, None, None)[0].float().cpu(),
        parents=rig.smplx_layer.parents.long().cpu(),
    )
    if not all(torch.isfinite(v).all() for v in a.values() if torch.is_tensor(v)):
        raise FloatingPointError(folder)
    if a["query_points"].shape != (40000, 3):
        raise ValueError(a["query_points"].shape)
    torch.save(a, folder / "avatar.pt")
    print(folder.name, {k: tuple(v.shape) for k, v in a.items() if torch.is_tensor(v)}, flush=True)


if __name__ == "__main__":
    args = common(argparse.ArgumentParser()).parse_args()
    torch.manual_seed(42)
    model = backbone()
    for row in selected(args):
        folder = args.run / row["id"]
        if not (folder / "avatar.pt").exists():
            export(model, folder)
