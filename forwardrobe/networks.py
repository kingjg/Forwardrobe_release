"""Pointwise garment color, skinning and motion-conditioned Gaussian residuals."""

import torch
from torch import nn

from .vlm import DIM


class Albedo(nn.Module):
    def __init__(self):
        super().__init__()
        size = 3 + 768 + DIM + 67
        self.net = nn.Sequential(
            nn.LayerNorm(size),
            nn.Linear(size, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.net[-1].weight, std=1e-5)

    def forward(self, xyz, context, local):
        features = torch.cat((xyz, context.expand(len(xyz), -1), local), dim=-1)
        return self.net(features).tanh()


class MotionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(405), nn.Linear(405, 384), nn.GELU(), nn.Linear(384, 384)
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 32, 384))
        layer = nn.TransformerEncoderLayer(
            384, 6, 1536, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(384)

    def forward(self, sequence):
        x = self.input_proj(sequence) + self.pos_embed[:, : sequence.size(1)]
        return self.out_norm(self.encoder(x))


class Skinning(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(61, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 55)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xyz, scales, weights):
        weights = weights.clamp_min(1e-8)
        prior = weights / weights.sum(-1, keepdim=True)
        x = torch.cat((xyz, scales.abs().clamp_min(1e-6).log(), prior), dim=-1)
        correction = 0.35 * self.net(x).tanh()
        return (prior.log() + correction).softmax(-1), correction


def encode(x):
    frequencies = 2.0 ** torch.arange(8, device=x.device, dtype=x.dtype)
    phase = (x[..., None, :] * frequencies[:, None] * torch.pi).flatten(-2)
    return torch.cat((x, phase.sin(), phase.cos()), dim=-1)


def projection(n, output=192):
    return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, output), nn.GELU())


def prediction(n):
    head = projection(192)
    head.append(nn.Linear(192, n))
    nn.init.normal_(head[-1].weight, std=1e-4)
    nn.init.zeros_(head[-1].bias)
    return head


class TokenBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(192)
        self.attn = nn.MultiheadAttention(192, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(192)
        self.mlp = nn.Sequential(nn.Linear(192, 384), nn.GELU(), nn.Dropout(0), nn.Linear(384, 192))

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class GarmentAdapter(nn.Module):
    """Attend over 512 spatial cells, one global descriptor and a 15-frame pose window."""

    def __init__(self):
        super().__init__()
        self.context_proj = projection(640)
        self.query_proj = projection(51)
        self.highfreq_proj = projection(243, 96).extend([nn.Linear(96, 192), nn.GELU()])
        self.point_context_proj = projection(67)
        self.trunk_in = projection(768)
        axis = torch.linspace(-1, 1, 8)
        self.register_buffer("cells", torch.cartesian_prod(axis, axis, axis), persistent=False)
        self.token_pos_proj = projection(51)
        self.context_token_proj = projection(192)
        self.motion_token_proj = projection(384)
        self.token_blocks = nn.Sequential(TokenBlock(), TokenBlock())
        self.token_norm = nn.LayerNorm(192)
        self.point_token_fuse = projection(384)
        self.offset_head = prediction(3)
        self.geometry_head = prediction(8)
        self.appearance_head = prediction(4)

    def frame(self, xyz, context, local, motion):
        global_code = self.context_proj(context[None])
        broadcast = global_code.expand(len(xyz), -1)
        pe = encode(xyz)
        fine = self.highfreq_proj(torch.cat((pe, broadcast), dim=1))
        features = [self.query_proj(pe), broadcast, fine, self.point_context_proj(local)]
        points = self.trunk_in(torch.cat(features, dim=1))

        # Pool each subject separately, with a grid fitted to its garment bounds.
        low, high = xyz.amin(0), xyz.amax(0)
        uvw = (xyz - low) / (high - low).clamp_min(1e-5)
        i, j, k = (uvw.clamp(0, 0.999999) * 8).long().unbind(1)
        index = (i * 8 + j) * 8 + k
        pool = points.new_zeros((512, 192)).index_add_(0, index, points)
        count = points.new_zeros(512).index_add_(0, index, points.new_ones(len(index)))
        cells = pool / count.clamp_min(1)[:, None] + self.token_pos_proj(encode(self.cells))
        tokens = torch.cat(
            (self.context_token_proj(global_code), self.motion_token_proj(motion), cells)
        )
        attended = self.token_norm(self.token_blocks(tokens[None]))[0, -512:]
        h = self.point_token_fuse(torch.cat((points, attended[index]), dim=-1))
        return torch.cat(
            (self.offset_head(h), self.geometry_head(h), self.appearance_head(h)), dim=-1
        )

    def forward(self, xyz, context, local, motion):
        output = torch.stack(
            [self.frame(*args) for args in zip(xyz, context, local, motion, strict=True)]
        )
        offset, opacity, scales, rotation, color, shadow = output.split((3, 1, 3, 4, 3, 1), dim=-1)
        return {
            "offset_xyz": offset,
            "opacity": opacity,
            "scaling": scales,
            "rotation": rotation,
            "shs": color.unsqueeze(2),
            "shadow": shadow,
        }
