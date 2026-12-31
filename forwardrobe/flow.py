"""Target-flow aligned error of consecutive RGB changes inside the reference garment."""

import cv2
import torch
from torch.nn import functional as F


class Alignment:
    def __init__(self, side, resolution=256):
        self.size = resolution
        self.side = side
        self.prev = None
        self.estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        axis = (torch.arange(side, device="cuda") + 0.5) * 2 / side - 1
        self.grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)

    def step(self, image, mask):
        n = self.size
        gray = cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (n, n), interpolation=cv2.INTER_AREA
        )
        prior = self.prev
        self.prev = (gray, mask)
        if prior is None:
            self.support = torch.zeros_like(mask)
            return
        previous, old_mask = prior
        backward = self.estimator.calc(gray, previous, None)
        forward = self.estimator.calc(previous, gray, None)

        def tensor(a):
            x = torch.as_tensor(a, device=mask.device).permute(2, 0, 1)[None]
            return F.interpolate(x, (self.side, self.side), mode="bilinear", align_corners=False)[
                0
            ].permute(1, 2, 0)

        back = tensor(backward)
        self.warp = self.grid + back * (2 / n)
        field = self.sample(torch.cat([tensor(forward), old_mask[..., None].float()], -1))
        consistent = (field[:, :, :2] + back).norm(dim=2) < 1.0
        self.support = mask & (field[:, :, 2] > 0.999) & consistent

    def sample(self, x):
        return F.grid_sample(
            x.permute(2, 0, 1)[None], self.warp[None], mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)

    def compare(self, cur, prev):
        err = (cur - self.sample(prev)).abs().mean(2)
        return (err * self.support).sum() / self.support.sum().clamp_min(1)
