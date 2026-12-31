"""Local interpolation of the original 13-sample garment skinning field onto a cage."""

import torch
from scipy.spatial import cKDTree

from .geometry import guide_legs, neutral


def skin_attachment(a, m, c, i, k):
    """Transfer a small set of structural landmarks from the initialized avatar.

    Homogeneous rest positions and blended 55-joint weights are cached once.
    This preserves correlations between joint assignment and point location.
    """
    x = neutral(a)
    cloth = a["cloth"] & ~a["protected"] & (a["opacity"][:, 0] > 0.18)
    ids = torch.where(cloth)[0]
    h = c.height[i]
    root = guide_legs(a, a["joints"][None], h)[0].mean(1)
    root[:, 0] += c.xbias[i] * 0.4
    pos = root[:, None].expand(len(i), len(k), 3).clone()
    pos[:, :, 0] += c.radius[i, None] * c.ux[k]
    pos[:, :, 2] += c.depth[i, None] * c.uz[k]
    pos[:, :, 1] -= c.hem[k][None] * (h[:, None] / c.length) ** 4
    points = pos.flatten(0, 1)
    near = cKDTree(x[ids].cpu().numpy()).query(points.cpu().numpy(), k=28)[1]
    nb = ids[torch.as_tensor(near, device=x.device)]
    dp = x[nb] - points[:, None]
    sq = dp.square().sum(-1)
    q = torch.softmax(-sq / (2 * 0.025**2) + a["opacity"][nb, 0].log(), -1)
    # Pre-sum the linear blend over the neighborhood. This avoids deforming
    # all nearest neighbors for every frame when evaluating a full sequence.
    v4 = torch.cat((x[nb] - 0.35 * dp, torch.ones_like(dp[:, :, :1])), dim=-1)
    basis = (a["weights"][nb].transpose(1, 2) @ (v4 * q[:, :, None])).flatten(1)
    transforms = m["matrices"][:, :, :3, :].transpose(1, 2).flatten(2)
    ctrl = (basis @ transforms.transpose(1, 2)).view(len(transforms), len(i), len(k), 3)
    return ctrl + m["trans"][:, None, None]
