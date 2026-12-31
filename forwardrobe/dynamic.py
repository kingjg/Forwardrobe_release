"""Frozen subject assets + trainable motion-conditioned garment model."""

import torch
import torch.nn.functional as F
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d
from torch import nn

from .label import knn
from .networks import Albedo, GarmentAdapter, MotionEncoder, Skinning
from .render import joint_matrices, lbs, load, load_avatar, splat
from .vlm import DIM


def windows(m, ids):
    # Clamping is done in video time, never across gaps between sampled target windows.
    loc = {t: i for i, t in enumerate(m["indices"])}
    idx = [[loc[min(m["count"] - 1, max(0, t + d))] for d in range(-7, 8)] for t in ids]
    idx = torch.tensor(idx, device=m["pose"].device)
    pose = matrix_to_rotation_6d(axis_angle_to_matrix(m["pose"][idx][:, :, :22])).flatten(2)
    return motion_features(torch.cat((pose, m["trans"][idx]), -1))


def motion_features(x):
    velocity = torch.diff(x, dim=1, prepend=x[:, :1])
    acceleration = torch.diff(velocity, dim=1, prepend=velocity[:, :1])
    return torch.cat([x, velocity, acceleration], -1)


def prepare_graph(a):
    idx = knn(a["centers"])
    a["knn"] = idx
    d = (a["centers"][idx] - a["centers"][:, None]).norm(dim=-1)
    # Transfer displacements to nearby *body* points only at mixed boundaries.
    w = torch.exp(-0.5 * (d / 0.018) ** 2) * a["cloth"][idx] * (d < 0.045)
    a["blend"] = (
        0.65
        * w
        / w.sum(1, keepdim=True).clamp_min(1.0)
        * w.amax(1, keepdim=True)
        * (~a["cloth"])[:, None]
    )
    a["ids"] = torch.where(a["cloth"])[0]
    a["local"] = torch.cat(
        [
            a["shs"][:, 0],
            a["scaling"].clamp_min(1e-7).log(),
            a["rotation"],
            a["opacity"],
            a["membership"][:, None],
            a["weights"],
        ],
        1,
    )
    return a


def scene(folder, motion=None, device="cuda"):
    a = load_avatar(folder, device)
    m = load(motion or folder / "motion.pt", device)
    m["loc"] = {t: i for i, t in enumerate(m["indices"])}
    m["matrices"] = joint_matrices(a, m)
    return prepare_graph(a), m


def compose(offset, a):
    return offset + (a["blend"][:, :, None] * offset[a["knn"]]).sum(1)


def project_frame(a, m, t, xyz, weights, rotation):
    i = m["loc"][t]
    return lbs(a, xyz, weights, rotation, m["matrices"][i], m["trans"][i])


def baseline(a, m, t, K, size, initialized=False):
    x, w = (
        (a["centers"], a["weights"])
        if initialized
        else (a["query_points"] + a["offset_xyz"], a["skinning_weights"])
    )
    xyz, q = project_frame(a, m, t, x, w, a["rotation"])
    return splat(a, xyz, q, torch.eye(4, device=K.device), K, size)[0]


def apply_residuals(a, d, color, w, out=None, composition=True):
    """Share the same bounded update between cached playback and differentiable training."""

    def expand(v):
        return v.new_zeros(len(a["centers"]), v.shape[-1]).index_copy(0, a["ids"], v)

    mid = len(d["offset_xyz"]) // 2
    disp = 0.1 * d["offset_xyz"].tanh()
    shadow = F.softplus(d["shadow"] - 0.5)
    off = expand(disp[mid])
    gain = torch.exp(-0.05 * expand(shadow[mid])).clamp(0.55, 1.0)
    # LHM-1B stores its degree-zero appearance directly in RGB space.
    color = color + 0.05 * expand(d["shs"][mid, :, 0].tanh())
    scales = a["scaling"] * (0.03 * expand(d["scaling"][mid].tanh())).exp()
    opacity = (a["opacity"] + 0.03 * expand(d["opacity"][mid].tanh())).clamp(0, 1)
    rotation = F.normalize(a["rotation"] + 0.03 * expand(d["rotation"][mid].tanh()), dim=-1)
    xyz = a["centers"] + (compose(off, a) if composition else off)
    if out is None:
        return dict(a, scaling=scales, opacity=opacity, rotation=rotation), xyz, w, color, gain, {}
    out.update(
        curr_offset_xyz=off[None],
        base_garment_points_world=a["centers"][None],
        garment_points_world=xyz[None],
        shadow_strength=expand(shadow[mid])[None],
    )
    if mid > 0:
        out.update(
            prev_offset_xyz=expand(disp[mid - 1])[None],
            next_offset_xyz=expand(disp[mid + 1])[None],
            prev_shadow_strength=expand(shadow[mid - 1])[None],
            next_shadow_strength=expand(shadow[mid + 1])[None],
        )
    return dict(a, scaling=scales, opacity=opacity, rotation=rotation), xyz, w, color, gain, out


class Forwardrobe(nn.Module):
    def __init__(self):
        super().__init__()
        self.static = Albedo()
        self.motion = MotionEncoder()
        self.vision = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU())
        self.language = nn.Sequential(nn.Linear(DIM, 128), nn.SiLU(), nn.Linear(128, 128))
        self.skin = Skinning()
        self.adapter = GarmentAdapter()

    def stage(self, name):
        for k, p in self.named_parameters():
            p.requires_grad_(name == "joint" or (name == "static") == k.startswith("static."))

    def deform(self, a, m, t, stage="joint", temporal=False, composition=True):
        ids = a["ids"]
        x = a["centers"][ids]
        local = a["local"][ids]
        cond = torch.cat([a["dino"], a["vlm"]])
        static = self.static(x, cond, local) * 0.012

        def expand(v):
            return v.new_zeros(len(a["centers"]), v.shape[-1]).index_copy(0, ids, v)

        static = expand(static)
        out = {
            "static_albedo_delta": static[None],
            "cloth_point_mask": a["cloth"][None],
            "knn_index": a["knn"][None],
            "outer": a["outer"],
        }
        color = a["shs"][:, 0] + static
        if stage == "static":
            return a, a["centers"], a["weights"], color, color.new_ones(len(color), 1), out
        times = [t - 1, t, t + 1] if temporal else [t]
        win = windows(m, times)
        tokens = self.motion(win)
        context = torch.cat(
            [
                tokens[:, 7],
                self.vision(a["dino"]).expand(len(times), -1),
                self.language(a["vlm"]).expand(len(times), -1),
            ],
            1,
        )
        d = self.adapter(
            x.expand(len(times), -1, -1), context, local.expand(len(times), -1, -1), tokens
        )
        learned, logits = self.skin(x, a["scaling"][ids], a["weights"][ids])
        w = a["weights"].index_copy(0, ids, learned)
        out["skinning_residual_logits"] = expand(logits)[None]
        return apply_residuals(a, d, color, w, out, composition)

    def forward(self, a, m, t, K, size, stage="joint", temporal=False, composition=True, view=None):
        attr, centers, w, color, gain, out = self.deform(a, m, t, stage, temporal, composition)
        xyz, q = project_frame(attr, m, t, centers, w, attr["rotation"])
        V = torch.eye(4, device=K.device) if view is None else view
        channels = [color * gain]
        if temporal and stage != "static":
            channels.extend([color, gain])
        pixels, alpha = splat(attr, xyz, q, V, K, size, colors=torch.cat(channels, 1))
        out.update(
            pred_rgb=pixels[None, :, :, :3].permute(0, 3, 1, 2).clamp(0, 1),
            comp_mask=alpha[None, None],
        )
        if len(channels) > 1:
            out.update(
                pred_rgb_base_color=pixels[None, :, :, 3:6].permute(0, 3, 1, 2),
                comp_rgb_shading=pixels[None, :, :, 6].unsqueeze(1).expand(-1, 3, -1, -1),
            )
        return out
