"""Leg guides in the neutral and posed SMPL-X frames."""

import torch


def neutral(a):
    mat = (a["weights"] @ a["transform_mat_neutral_pose"].reshape(-1, 16)).reshape(-1, 4, 4)
    pos = (
        (mat[:, :3, :3] @ a["centers"][:, :, None]).squeeze(-1) + mat[:, :3, 3] + a["shape_offset"]
    )
    return pos


def skirt_length(a):
    keep = a["cloth"] & ~a["protected"] & (a["opacity"][:, 0] > 0.30)
    if keep.sum() < 50:
        return None
    return float((a["joints"][0, 1] - torch.quantile(neutral(a)[keep, 1], 0.005)).clamp(0.22, 1.05))


def guide_legs(a, joints, h):
    """Interpolate the two skeletal rails at distances h below the pelvis in meters.
    Output axes are frame, height, leg (right/left in a front view), coordinate.
    """
    y = a["joints"][0, 1] - a["joints"][:, 1]
    idx = torch.as_tensor([2, 1], device=y.device)
    out = joints[:, None, 0, None].expand(-1, len(h), 2, -1)
    for joint_start, joint_end, limit in [
        (idx * 0, idx, 1.0),
        (idx, idx + 3, 1.0),
        (idx + 3, idx + 6, 1.16),
    ]:
        u = (h[:, None] - y[joint_start]) / (y[joint_end] - y[joint_start]).clamp_min(0.01)
        u = u.clamp(0, limit)
        out = out + u[None, :, :, None] * (
            joints[:, None, joint_end] - joints[:, None, joint_start]
        )
    return out
