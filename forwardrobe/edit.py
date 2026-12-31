"""Optional canonical edits for two avatars with the same LHM template."""

import torch
from scipy.spatial import cKDTree

from .label import knn

PER_POINT = (
    "centers",
    "weights",
    "query_points",
    "offset_xyz",
    "rotation",
    "scaling",
    "opacity",
    "shs",
    "membership",
    "strength",
    "cloth",
    "outer",
    "skinning_weights",
    "rotation_lock",
    "protected",
)


def extract(a):
    ids = torch.where(a["cloth"])[0]
    g = {k: a[k][ids] for k in PER_POINT}
    g.update(template_ids=ids, dino=a["dino"], vlm=a["vlm"])
    return g


def recolor(a, hex_color):
    value = bytes.fromhex(hex_color.lstrip("#"))
    if len(value) != 3:
        raise ValueError("Use six-digit RGB")
    rgb = a["shs"][:, 0]
    tint = rgb.new_tensor(list(value)) / 255.0
    luma = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
    cloth = a["cloth"] & (a["opacity"][:, 0] > 0.01)
    # Keep the toe and heel region out of the tint, even for white shoes.
    cloth &= ~torch.isin(a["skinning_weights"].argmax(1), a["parents"].new_tensor([10, 11]))
    visible = cloth & (a["opacity"][:, 0] > 0.25)
    if not visible.any():
        raise ValueError("No visible garment to recolor")
    ref = luma[visible].median().clamp_min(0.05)
    adjusted = tint[None] * (luma[:, None] / ref).clamp(0, 3)
    a["shs"] = torch.where(cloth[:, None], adjusted.clamp(0, 1), rgb)[:, None]


def complete_limbs(a, garment_ids):
    """Estimate the color of exposed forearms and calves from nearby skin."""
    a = {k: v.clone() if torch.is_tensor(v) else v for k, v in a.items()}
    missing = a["cloth"].clone()
    missing[garment_ids] = False
    # In the absence of a 2D try-on prior, only fill exposed limb segments.
    # Use target template geometry and a robust color estimate from its visible skin.
    bone = a["skinning_weights"].argmax(-1)
    for region, visible in [
        ([16, 17, 18, 19, 20, 21], [18, 19, 20, 21]),
        ([4, 5, 7, 8], [4, 5, 7, 8]),
    ]:
        use = missing & torch.isin(bone, bone.new_tensor(region))
        skin = (
            (~a["cloth"]) & torch.isin(bone, bone.new_tensor(visible)) & (a["opacity"][:, 0] > 0.5)
        )
        if not skin.any() or not use.any():
            continue
        tone = a["shs"][skin, 0].median(0).values
        a["shs"][use, 0] = tone
        a["centers"][use] = a["query_points"][use]
        a["weights"][use] = a["skinning_weights"][use]
        a["opacity"][use] = 0.9
        a["scaling"][use] = 0.008
        a["cloth"][use] = False
        a["membership"][use] = 0.0
    return a


def transfer(a, g):
    """Fit the donor garment to the recipient rig and retain its shape blend offsets."""
    ids = g["template_ids"]
    a = complete_limbs(a, ids)
    body = ~a["cloth"]
    if not torch.allclose(a["query_points"][ids], g["query_points"], atol=1e-4):
        raise ValueError("Transfer requires the shared canonical SMPL-X template")
    b = a["centers"][body]
    c = g["centers"]
    if min(len(b), len(c)) < 9:
        raise ValueError("Insufficient garment/body points")
    # Orient local body-plane normals using the outward template direction.
    dist, nb = cKDTree(b.cpu().numpy()).query(c.cpu().numpy(), k=8)
    nearby = b[torch.as_tensor(nb, device=b.device)]
    surf = nearby.mean(1)
    rel = nearby - surf[:, None]
    normal = torch.linalg.eigh(rel.transpose(1, 2) @ rel).eigenvectors[:, :, 0]
    outward = c - g["query_points"]
    normal = torch.where((normal * outward).sum(1, keepdim=True) < 0, -normal, normal)
    depth = ((c - surf) * normal).sum(1, keepdim=True)
    fade = torch.exp(
        -0.5 * (torch.as_tensor(dist[:, 0], device=b.device, dtype=b.dtype)[:, None] / 0.025) ** 2
    )
    corr = normal * (0.008 - depth).clamp(0, 0.015) * fade
    corr = 0.5 * corr + 0.5 * corr[knn(c)].mean(1)
    moved = c + corr
    distance, nearest = cKDTree(moved.cpu().numpy()).query(b.cpu().numpy())
    distance = torch.as_tensor(distance, device=b.device, dtype=b.dtype)
    cover = torch.exp(-0.5 * (distance / 0.018) ** 2) * g["opacity"][nearest, 0]
    # Soften attenuation at the boundary of the source garment.
    adjacent = knn(moved)
    support = ((moved[adjacent] - moved[:, None]).norm(dim=-1) < 0.027).float().mean(1)
    cover = cover * support[nearest]
    combined = {k: torch.cat([a[k][body], g[k]]) for k in PER_POINT}
    combined["centers"][len(b) :] = moved
    combined["opacity"][: len(b), 0] *= 1 - 0.9 * cover
    combined["shape_offset"] = torch.cat([a["shape_offset"][body], a["shape_offset"][ids]])
    combined.update(dino=g["dino"], vlm=g["vlm"])
    return {**a, **combined}
