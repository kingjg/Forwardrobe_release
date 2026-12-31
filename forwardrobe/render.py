"""Two-stage SMPL-X LBS and differentiable anisotropic splatting in OpenCV cameras."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from PIL import Image
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_quaternion,
    quaternion_multiply,
    quaternion_to_matrix,
)
from smplx.lbs import batch_rigid_transform

from .data import WEIGHTS
from .parsing import garment


@lru_cache(maxsize=8)
def rotation_lock(device="cuda"):
    """LHM's fixed orientation mask in its original query-point order."""
    from safetensors import safe_open

    with safe_open(WEIGHTS / "LHM-1B/model.safetensors", framework="pt") as f:
        mask = f.get_tensor("renderer.smplx_model.is_constrain_body")
    if mask.dtype != torch.bool or mask.shape != (40000,):
        raise ValueError("Expected the LHM-1B body constraint mask")
    return mask.to(device)


def load(path, device="cuda"):
    return torch.load(path, weights_only=True, map_location=device)


def load_avatar(folder, device="cuda"):
    a = load(folder / "avatar.pt", device)
    a.update(load(folder / "asset.pt", device))
    return a


def image(tensor):
    return Image.fromarray(
        (tensor.detach().float().cpu().clamp(0, 1).numpy() * 255 + 0.5).astype("uint8")
    )


def camera(size, device="cuda", back=False):
    # A front-facing subject in SMPL-X has +Y up and faces +Z.
    view = torch.diag(
        torch.tensor([-1.0, -1.0, 1.0, 1.0] if back else [1.0, -1.0, -1.0, 1.0], device=device)
    )
    view[:3, 3] = view.new_tensor([0.0, -0.42, 4.0])
    return view, view.new_tensor(
        [[size * 2.04, 0, size / 2], [0, size * 2.04, size / 2], [0, 0, 1]]
    )


def target(folder, m, idx, size, device="cuda"):
    """One common body-centered white canvas for reference, prediction and all baselines."""
    path = Path(folder) / "frames"
    rgb = np.asarray(Image.open(path / f"{idx}.jpg").convert("RGB")).copy()
    lab = np.asarray(Image.open(path / f"{idx}.png"))
    rgb[lab == 0] = 255
    y, x = np.where(lab > 0)
    side = max(np.ptp(y) + 1, np.ptp(x) + 1) * 1.1
    ratio = size / side
    t = np.eye(3, dtype="float32")
    t[0, 0] = t[1, 1] = ratio
    t[:2, 2] = [
        size / 2 - ratio * (x.max() + x.min()) / 2,
        size / 2 - ratio * (y.max() + y.min()) / 2,
    ]
    rgb = cv2.warpAffine(
        rgb, t[:2], (size, size), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR
    )
    lab = cv2.warpAffine(lab, t[:2], (size, size), flags=cv2.INTER_NEAREST)
    K = torch.as_tensor(t, device=device) @ m["K"].to(device)
    return (
        torch.as_tensor(rgb, device=device).float() / 255,
        torch.as_tensor(garment(lab), device=device).float(),
        torch.as_tensor(lab != 0, device=device).float(),
        K,
    )


def joint_matrices(a, motion):
    pose = motion["pose"]
    n = len(pose)
    _, trans = batch_rigid_transform(
        axis_angle_to_matrix(pose), a["joints"].expand(n, -1, -1), a["parents"].cpu()
    )
    return trans


def lbs(a, centers, weights, rotation, matrix, translation):
    # The shared large-pose template is first brought to rest, then shaped and posed.
    def per_point(t):
        return (weights @ t.reshape(len(t), 16)).reshape(-1, 4, 4)[:, :3, :]

    def transform(t, x):
        return (t[:, :, :3] @ x[:, :, None]).squeeze(-1) + t[:, :, 3]

    rest = per_point(a["transform_mat_neutral_pose"])
    posed = per_point(matrix)
    neutral = transform(rest, centers) + a["shape_offset"]
    xyz = transform(posed, neutral) + translation
    quat = F.normalize(matrix_to_quaternion(posed[:, :, :3] @ rest[:, :, :3]), dim=-1)
    if (lock := a.get("rotation_lock")) is not None:
        quat = torch.where(lock[:, None], quat.new_tensor([1, 0, 0, 0]), quat)
    return xyz, quaternion_multiply(quat, rotation)


def splat(a, xyz, q, view, K, size, colors=None, bg=1.0):
    if colors is None:
        colors = a["shs"][:, 0, :]
    rgb, alpha, _ = rasterization(
        xyz.contiguous(),
        F.normalize(q, dim=-1).contiguous(),
        a["scaling"].contiguous(),
        a["opacity"].flatten().contiguous(),
        colors.contiguous(),
        view[None].contiguous(),
        K[None].contiguous(),
        size,
        size,
        packed=False,
        backgrounds=colors.new_full((1, colors.shape[-1]), bg),
    )
    return rgb[0], alpha[0, :, :, 0]


def project(x, V, K, size):
    uvz = (x @ V[:3, :3].T + V[:3, 3]) @ K.T
    uv = uvz[:, :2] / uvz[:, 2:].clamp_min(1e-5)
    return 2 * uv / size - 1


def views(a, m, K, size):
    centers = a["query_points"] + a["offset_xyz"]
    xyz, q = lbs(
        a, centers, a["skinning_weights"], a["rotation"], joint_matrices(a, m)[0], m["trans"][0]
    )
    yield xyz, q, torch.eye(4, device=K.device), K
    for back in (False, True):
        yield centers, a["rotation"], *camera(size, K.device, back)


@dataclass
class Posed:
    xyz: torch.Tensor
    q: torch.Tensor
    scale: torch.Tensor
    opacity: torch.Tensor
    color: torch.Tensor
    cloth: torch.Tensor
    cov: torch.Tensor | None = None

    def covariance(self):
        if self.cov is not None:
            return self.cov
        b = quaternion_to_matrix(self.q) * self.scale[:, None]
        return b @ b.transpose(1, 2)

    def render(self, K, side, view=None, extra=None):
        """RGB + semantic visibility + uncomposited alpha, all from the same depth sort."""
        if view is None:
            view = torch.eye(4, device=K.device)
        ch = torch.cat([self.color, self.cloth[:, None].to(self.color.dtype)], -1)
        if extra is not None:
            ch = torch.cat((ch, extra), dim=1)
        bg = ch.new_zeros((1, ch.shape[-1]))
        bg[:, :3] = 1.0
        rgb, alpha, _ = rasterization(
            self.xyz.contiguous(),
            None if self.cov is not None else F.normalize(self.q, dim=-1).contiguous(),
            None if self.cov is not None else self.scale.contiguous(),
            self.opacity.flatten().contiguous(),
            ch.contiguous(),
            view[None].contiguous(),
            K[None].contiguous(),
            side,
            side,
            packed=False,
            backgrounds=bg,
            covars=self.cov,
        )
        fields = (rgb[0, :, :, :3].clamp(0, 1), rgb[0, :, :, 3], alpha[0, :, :, 0])
        if extra is not None:
            return (*fields, rgb[0, :, :, 4:])
        return fields


def canvas(frame, side, labels=False):
    import cv2

    h, w = frame.shape[:2]
    n = max(h, w)
    b = np.full((n, n, *frame.shape[2:]), 0 if labels else 255, dtype=frame.dtype)
    y, x = (n - h) // 2, (n - w) // 2
    b[y : y + h, x : x + w] = frame
    return cv2.resize(
        b, (side, side), interpolation=cv2.INTER_NEAREST if labels else cv2.INTER_LINEAR
    )


def posed_joints(a, m):
    tr = m["matrices"]
    return (
        (tr[:, :, :3, :3] @ a["joints"][None, :, :, None]).squeeze(-1)
        + tr[:, :, :3, 3]
        + m["trans"][:, None]
    )
