"""Local silhouette diagnostics at the two ends of a skirt opening."""

import cv2
import torch
import torch.nn.functional as F

from .skirt.geometry import guide_legs


class RimProbe:
    """Two 18 cm discs in the pose of the skeleton, shared across all methods."""

    def __init__(self, avatar, joints, length, camera, size):
        end = guide_legs(avatar, joints, camera.new_tensor([length]))[:, 0]
        p = end @ camera.T
        self.centers = p[..., :2] / p[..., 2:].clamp_min(0.01)
        self.scale = camera[0, 0] / end[..., 2, None, None, None].clamp_min(0.01)
        self.size = size
        axis = torch.arange(-96, 96, device=camera.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.disc = (x.square() + y.square() <= 81**2).cpu().numpy()
        self.offset = torch.stack((x, y), dim=-1).float() / 450
        self.large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def grid(self, t):
        pos = self.centers[t, :, None, None] + self.offset * self.scale[t]
        return ((pos * 2 / self.size) - 1).reshape(1, 384, 192, 2)

    @staticmethod
    def sample(alpha, garment, grid):
        data = torch.stack((alpha, garment))[None]
        return F.grid_sample(data, grid, align_corners=False)[0]

    def measure(self, images):
        """Count thin projections outside a two-pixel tolerance of the opened mask.

        A second count requires visible cloth at the same pixel. This excludes
        most fingers, shoes and hair crossing an evaluation disc.
        """
        batch = torch.stack(images).clamp(0, 1).mul(255).round().byte().cpu().numpy()
        rows = []
        for alpha, garment in batch:
            silhouette = (alpha > 127).astype("uint8")
            opened = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, self.large)
            tips = (silhouette > 0) & (cv2.dilate(opened, self.small) == 0)
            cloth = tips & (garment > 127)
            total = tips.reshape(2, 192, 192)[:, self.disc].sum()
            visible = cloth.reshape(2, 192, 192)[:, self.disc].sum()
            rows.append((float(total), float(total >= 12), float(visible), float(visible >= 12)))
        return images[0].new_tensor(rows)
