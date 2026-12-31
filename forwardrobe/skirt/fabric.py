"""Inference-time material coordinates for a continuous articulated lower skirt.

The shared waist and leg centre lines are taken from the subject's SMPL-X rig.
This is an optional extension of refined seam initialization, gated in exactly
the same way. Material samples are 3D Gaussians, jointly depth sorted with LHM.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..render import Posed
from .geometry import guide_legs, neutral
from .pattern import smoothstep


@dataclass(frozen=True)
class FabricOptions:
    pitch: float = 0.0032
    sigma: float = 0.88
    normal: float = 0.00115
    opacity: float = 0.98
    depth: float = 1.0
    spread: float = 1.0
    bend: float = 0.35
    sink: float = 0.038
    folds: float = 0.004
    shading: float = 0.08
    shoulder: float = 0.30
    retained: float = 0.00
    start: float = 0.030
    fade: float = 0.135
    slit: float = 1.0
    hem: float = 1.0
    length: float = 1.0
    lag: float = 0.0


def gradient(x):
    return torch.cat((x[1:2] - x[:1], 0.5 * (x[2:] - x[:-2]), x[-1:] - x[-2:-1]), dim=0)


def surface_frame(p):
    # The periodic derivative at the side seam uses the last *and* first sample.
    du = 0.5 * (p.roll(-1, 1) - p.roll(1, 1))
    dv = gradient(p)
    normal = F.normalize(torch.linalg.cross(du, dv, dim=-1), dim=-1, eps=1e-9)
    return du, dv, normal


def fabric_covariance(p, sigma, thickness):
    du, dv, n = surface_frame(p)
    b = torch.stack((sigma * du, sigma * dv, thickness * n), dim=-1).view(-1, 3, 3)
    return (b @ b.transpose(1, 2)).contiguous(), n


def local_axis(v, down, new_down):
    """Minimal rotation from down to new_down using the Rodrigues formula."""
    cross = torch.linalg.cross(down, new_down, dim=-1)
    cosine = (down * new_down).sum(-1, keepdim=True)
    a = torch.linalg.cross(cross, v, dim=-1)
    return v + a + torch.linalg.cross(cross, a, dim=-1) / (1.0 + cosine).clamp_min(0.05)


class Surface:
    def __init__(self, a, m, c, opt):
        self.a = a
        self.c = c
        self.opt = opt
        self.origin = m["j3d"][:, 0]
        self.root = m["matrices"][:, 0, :3, :3]
        self.rails = guide_legs(a, m["j3d"], c.height * opt.length)
        ref = guide_legs(a, c.ref_joints[None], c.height)
        base = (ref[0, :, 1] - ref[0, :, 0]) * 0.5 @ c.ref_rotation
        self.span = base[:, 0].clamp(0.0, 0.125)
        self.refcenter = ((ref[0].mean(1) - c.ref_joints[0]) @ c.ref_rotation)[:, 0]
        self.xoffset = (c.xbias - self.refcenter).clamp(-0.024, 0.024)
        self.d = c.height / c.length
        self.fade = smoothstep((c.height - opt.start) / opt.fade)
        self.opening = c.opening * opt.slit
        neut = neutral(a)
        y = a["joints"][0, 1] - neut[:, 1]
        # Preserve all non-cloth and protected labels and avoid touching the torso.
        edit = a["cloth"] & ~a["protected"]
        fade = smoothstep((y - opt.start - 0.048) / opt.fade)
        self.retain = 1.0 - (1.0 - opt.retained) * fade * edit
        self.initial_color = c.front
        self.material_alpha = (opt.opacity * self.fade[:, None] * (1.0 - self.opening)).flatten()
        self.mask = torch.ones_like(self.material_alpha, dtype=torch.bool)
        self.yx = c.ux[None, :, None]
        self.yz = c.uz[None, :, None]
        theta = torch.atan2(c.ux, c.uz)
        w = self.d[:, None]
        self.pleats = (
            opt.folds
            * (0.26 + 0.74 * w)
            * (
                0.66
                * torch.cos(19 * theta[None] + 0.64 * w + 0.52 * torch.sin(3 * theta[None] + w))
                + 0.31 * torch.cos(31 * theta[None] - 0.59 * w)
                + 0.29 * torch.sin(11 * theta[None] + 1.25 * w)
            )
        )
        self.light = self.root.new_tensor([-0.18, -0.76, -0.62])
        self.down = self.root.new_tensor([0.0, 1.0, 0.0])

    def __call__(self, b, t):
        o = self.opt
        pos = self.positions(t)
        cov, n = fabric_covariance(pos, o.sigma, o.normal)
        # Analytic, bounded illumination change on material normals. No screen-space fill.
        normal_shading = (n @ self.light).abs().clamp(0, 1)
        rgb = getattr(self, "pose_color", self.initial_color) * (
            1 + o.shading * (normal_shading[:, :, None] - 0.54)
        )
        retain, material = self.opacities(t)
        if getattr(self, "lining", None) is not None:
            base_xyz, base_cov, base_opacity = self.lining.base(b, self, t, retain, pos)
        else:
            base_xyz, base_cov, base_opacity = b.xyz, b.covariance(), b.opacity * retain
        xyz = torch.cat((base_xyz, pos.reshape(-1, 3)))
        scov = torch.cat((base_cov, cov))
        opacity = torch.cat((base_opacity, material))
        color = torch.cat((b.color, rgb.reshape(-1, 3)))
        return Posed(xyz, b.q, b.scale, opacity, color, torch.cat((b.cloth, self.mask)), scov)
