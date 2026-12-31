"""Inference cache for a fixed garment and a contiguous motion sequence."""

from dataclasses import replace

import torch

from .dynamic import apply_residuals, windows
from .render import Posed
from .residual import pose


class Playback:
    """Reuse avatar features and encode the same 15-frame windows in short batches."""

    @torch.inference_mode()
    def __init__(self, net, avatar, track, coefficients, batch=64):
        if net.training:
            raise ValueError("Playback requires eval mode")
        if track["indices"] != list(range(track["count"])):
            raise ValueError("Expected a contiguous motion track")
        if batch < 1:
            raise ValueError("Invalid batch size")
        self.avatar = a = avatar
        self.track = m = track
        self.net = net
        ids = a["ids"]
        self.centers = x = a["centers"][ids]
        self.local = a["local"][ids][None]
        self.base_color = net.deform(a, m, 0, stage="static")[3]
        self.vision = net.vision(a["dino"])[None]
        self.language = net.language(a["vlm"])[None]
        base = a["weights"][ids]
        learned, logits = net.skin(x, a["scaling"][ids], base)
        if coefficients.skin != 1:
            learned = (base.clamp_min(1e-8).log() + coefficients.skin * logits).softmax(-1)
        self.weights = a["weights"].index_copy(0, ids, learned)
        self.coefficients = replace(coefficients, skin=1)
        self.tokens = torch.cat(
            [
                net.motion(windows(m, range(i, min(i + batch, m["count"]))))
                for i in range(0, m["count"], batch)
            ]
        )

    @torch.inference_mode()
    def __call__(self, t):
        if not 0 <= t < len(self.tokens):
            raise IndexError(t)
        a = self.avatar

        tokens = self.tokens[t : t + 1]
        context = torch.cat((tokens[:, 7], self.vision, self.language), 1)
        d = self.net.adapter(self.centers[None], context, self.local, tokens)
        output = apply_residuals(a, d, self.base_color, self.weights)
        return Posed(*pose(a, self.track, t, output, self.coefficients), a["cloth"])
