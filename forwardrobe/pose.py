"""Run LHM's Multi-HMR model on real consecutive frames around each sampled target."""

import argparse

import cv2
import torch

from .data import VENDOR, common, frames, selected


def estimator():
    from engine.pose_estimation.pose_estimator import PoseEstimator

    with torch.serialization.safe_globals([argparse.Namespace]):
        obj = PoseEstimator(str(VENDOR / "LHM/pretrained_models/human_model_files"))
    # Native SDPA avoids materializing a 4096 x 4096 attention matrix per head.
    from types import MethodType

    def sdpa(self, x, attn_bias=None):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))

    for block in obj.mhmr_model.backbone.encoder.blocks:
        block.attn.forward = MethodType(sdpa, block.attn)
    obj.mhmr_model.output_mesh = False
    return obj


@torch.no_grad()
def predict(model, batch):
    x = []
    for _, image in batch:
        z, ox, oy = model.img_center_padding(image)
        norm, (px, py, scale, _, _) = model._preprocess(z)
        x.append(norm)
    K = model.get_camera_parameters().repeat(len(x), 1, 1)
    net = model.mhmr_model
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(torch.cat(x), det_thresh=0.2, K=K)
    if not out:
        return {}
    layer = net.smpl_layer[f"neutral_{net.num_betas}"]
    mesh = layer(
        out["rotvec"].float(),
        out["shape"].float(),
        out["loc"].float(),
        out["dist"].float(),
        None,
        K=out["K_det"].float(),
        expression=out["expression"].float(),
    )
    pose = layer.convert_standard_pose(out["rotvec"].float()).cpu()
    K = K[0].cpu()
    K[:2, 2] -= torch.tensor([px, py])
    K[:2] /= scale
    K[:2, 2] -= torch.tensor([ox, oy])
    results = {}
    for j, b in enumerate(out["idx"][0].tolist()):
        index = batch[b][0]
        score = float(out["scores_det"][j])
        if index not in results or results[index]["confidence"] < score:
            results[index] = {
                "pose": pose[j],
                "trans": mesh["transl_pelvis"][j].float().cpu().reshape(3),
                "betas": out["shape"][j, :10].float().cpu(),
                "K": K,
                "confidence": score,
            }
    return results


def estimate(row, model, args):
    dst = args.run / row["id"] / "motion.pt"
    if (
        dst.exists()
        and not args.force
        and (
            not args.full
            or len(torch.load(dst, map_location="cpu", weights_only=True)["indices"])
            == row["count"]
        )
    ):
        return
    n = row["count"]
    wanted = (
        set(range(n))
        if args.full
        else {
            max(0, min(n - 1, t + d)) for t in [row["ref"], *row["targets"]] for d in range(-8, 9)
        }
    )
    pred = {}
    batch = []
    for frame in frames(row, wanted):
        batch.append(frame)
        if len(batch) >= args.batch or frame[0] == max(wanted):
            pred.update(predict(model, batch))
            batch.clear()
    missing = sorted(wanted - pred.keys())
    if not pred or row["ref"] not in pred:
        raise ValueError(f"{row['id']} no source pose")
    # Never use a target's body shape to reconstruct a source. Fill missing motion only.
    good = tuple(pred)
    for t in missing:
        pred[t] = pred[min(good, key=lambda j: abs(t - j))]
    track = {key: torch.stack([pred[t][key] for t in sorted(wanted)]) for key in ["pose", "trans"]}
    track.update(
        indices=sorted(wanted),
        missing=missing,
        K=pred[row["ref"]]["K"],
        betas=pred[row["ref"]]["betas"],
        count=n,
    )
    track.update(height=frame[1].shape[0], width=frame[1].shape[1], fps=row.get("fps", 30.0))
    if not all(torch.isfinite(v).all() for v in track.values() if torch.is_tensor(v)):
        raise ValueError(row["id"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(track, dst)
    print(row["id"], len(wanted), "missing", len(missing), flush=True)


if __name__ == "__main__":
    p = common(argparse.ArgumentParser())
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--full", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    model = estimator()
    for row in selected(args):
        estimate(row, model, args)
