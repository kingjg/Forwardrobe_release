"""Gaussian garment labels from rendered masks and frozen image features."""

import argparse
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file
from scipy.spatial import cKDTree
from torch import nn

from .data import CHECKPOINTS, WEIGHTS, common, selected, subjects, write_json
from .parsing import garment, parse, parser_model
from .render import image, load, project, splat, target, views


def knn(x, k=8):
    if len(x) <= k:
        raise ValueError("Too few points for k-NN")
    idx = cKDTree(x.detach().cpu().numpy()).query(x.detach().cpu().numpy(), k=k + 1)[1]
    return torch.as_tensor(idx[:, 1:].copy(), device=x.device)


def sample(feature_map, coords):
    return F.grid_sample(feature_map, coords[None, None], align_corners=False)[0, :, 0].T


class Labeler(nn.Module):
    def __init__(self):
        super().__init__()
        self.dino = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64))
        self.encode = nn.Sequential(
            nn.Linear(3 + 36 + 11 + 3 + 64, 256), nn.SiLU(), nn.Linear(256, 256)
        )
        self.messages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(512), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 256)
                )
                for _ in range(2)
            ]
        )
        self.classify = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1))

    def forward(self, data):
        tokens = self.dino(data["tokens"]).T.reshape(1, 64, 24, 24)
        local = sample(tokens, data["uv"])
        h = self.encode(torch.cat([data["static"], local], -1))
        for layer in self.messages:
            h = h + layer(torch.cat([h, h[data["neighbors"]].mean(1)], 1))
        # A mask prior anchors ambiguous low-opacity points invisible to the render loss.
        cues = data["static"][:, -3:]
        prior = (cues.mean(-1, keepdim=True) - 0.5) * 6.0
        return (prior + self.classify(h)).sigmoid()


@torch.no_grad()
def prepare(folder, dino, parser, size):
    a, m = load(folder / "avatar.pt"), load(folder / "motion.pt")
    src, seg, _, K = target(folder, m, 0, size)
    x = F.interpolate(src.permute(2, 0, 1)[None], (384, 384), mode="bilinear", align_corners=False)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    tokens = dino.forward_features(x)[0, dino.num_prefix_tokens :]
    render_views = list(views(a, m, K, size))
    canonical = [splat(a, *v, size)[0] for v in render_views[1:]]
    segment, clothes = parser
    canonical_labels = parse(segment, [np.asarray(image(v)) for v in canonical])
    masks = [seg] + [torch.as_tensor(garment(l), device="cuda").float() for l in canonical_labels]
    # Sapiens sometimes labels bare calves as trousers. Reject confident skin/shoe
    # predictions in labeling views only. Evaluation always uses raw Sapiens masks.
    rgb = torch.stack([src, *canonical]).permute(0, 3, 1, 2)
    rgb = F.interpolate(rgb, (512, 512), mode="bilinear", align_corners=False)
    rgb = (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / rgb.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    logits = clothes(rgb).logits
    probs = F.interpolate(logits, (size, size), mode="bilinear", align_corners=False).softmax(1)
    exposed = probs[:, [9, 10, 11, 12, 13, 14, 15]].sum(1) > 0.65
    masks = [mask * (~veto) for mask, veto in zip(masks, exposed)]
    grids = [project(x, V, k, size) for x, _, V, k in render_views]
    cues = torch.cat([sample(mask[None, None], grid) for mask, grid in zip(masks, grids)], 1)
    centers = a["query_points"] + a["offset_xyz"]
    angles = centers[:, :, None] * (math.pi * 2 ** torch.arange(6, device="cuda"))
    static = torch.cat(
        [
            centers,
            angles.sin().flatten(1),
            angles.cos().flatten(1),
            a["opacity"],
            a["scaling"] * 50,
            a["rotation"],
            a["shs"][:, 0],
            cues,
        ],
        1,
    )
    image(torch.cat([src, *canonical], 1)).save(folder / "label_views.jpg", quality=96)
    return {
        "static": static,
        "uv": grids[0],
        "tokens": tokens,
        "neighbors": knn(centers),
        "views": render_views,
        "masks": masks,
        "a": a,
    }


def mask_loss(net, data):
    p = net(data)
    losses = []
    for view, mask in zip(data["views"], data["masks"]):
        pred, alpha = splat(data["a"], *view, len(mask), colors=p, bg=0.0)
        pred = pred[:, :, 0].clamp(1e-5, 1 - 1e-5)
        keep = alpha > 0.1
        bce = F.binary_cross_entropy(pred[keep], mask[keep])
        dice = 1 - (2 * (pred * mask).sum() + 1) / (pred.sum() + mask.sum() + 1)
        losses.append(bce + dice)
    cues = data["static"][:, -3:]
    consensus = cues.mean(1)
    confident = (consensus < 0.05) | (consensus > 0.95)
    consistency = F.binary_cross_entropy(p.flatten()[confident], consensus[confident])
    return torch.stack(losses).mean() + 0.25 * consistency


@torch.inference_mode()
def reference_labels(model, batch):
    x = torch.as_tensor(np.stack(batch), device="cuda").permute(0, 3, 1, 2).float() / 255
    z = F.interpolate(x, (512, 512), mode="bilinear", align_corners=False)
    z.sub_(z.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
    z.div_(z.new_tensor([0.229, 0.224, 0.225])[None, :, None, None])
    with torch.autocast("cuda", dtype=torch.float16):
        scores = model(z).logits
    return (
        F.interpolate(scores.float(), x.shape[-2:], mode="bilinear", align_corners=False)
        .argmax(1)
        .byte()
        .cpu()
        .numpy()
    )


def encoders():
    import timm

    dino = (
        timm.create_model(
            "vit_base_patch16_dinov3.lvd1689m",
            pretrained=False,
            checkpoint_path=str(WEIGHTS / "dinov3_base.safetensors"),
            dynamic_img_size=True,
        )
        .cuda()
        .eval()
    )
    from transformers import SegformerForSemanticSegmentation

    parser = (
        parser_model(),
        SegformerForSemanticSegmentation.from_pretrained(WEIGHTS / "segformer_b2_clothes")
        .cuda()
        .eval(),
    )
    return dino, parser


@torch.no_grad()
def save_labels(folder, net, data):
    p = net(data).flatten()
    labels = p > 0.5
    if not (0 < int(labels.sum()) < len(labels)):
        raise ValueError(f"{folder.name} degenerate labels")
    torch.save(
        {
            "point_labels": labels.cpu(),
            "point_probs": torch.stack([1 - p, p], 1).cpu(),
            "dino": data["tokens"].mean(0).cpu(),
        },
        folder / "labels.pt",
    )


def main(args):
    torch.manual_seed(42)
    rng = random.Random(42)
    cv2.setNumThreads(1)
    dino, parser = encoders()
    net = Labeler().cuda()
    cache = {}
    checkpoint = args.run / "labeler.safetensors"
    if args.fit:
        train = subjects(args.run, "train")
        if not train:
            raise ValueError("Missing training split")
        for row in train:
            sid = row["id"]
            cache[sid] = prepare(args.run / sid, dino, parser, args.size)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        for i in range(args.steps):
            data = cache[rng.choice(train)["id"]]
            opt.zero_grad(set_to_none=True)
            loss = mask_loss(net, data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if i % 25 == 0 or i + 1 == args.steps:
                print("label", i + 1, float(loss.detach()), flush=True)
        save_file(net.state_dict(), checkpoint)
        write_json(
            checkpoint.with_suffix(".json"),
            {"train": [r["id"] for r in train], "steps": args.steps},
        )
    else:
        checkpoint = args.checkpoint or CHECKPOINTS / "labeler.safetensors"
        net.load_state_dict(load_file(checkpoint))
    net.eval()
    with torch.no_grad():
        for row in selected(args):
            sid = row["id"]
            folder = args.run / sid
            data = cache.get(sid) or prepare(folder, dino, parser, args.size)
            rgb = np.asarray(Image.open(folder / "source.png").convert("RGB"))
            Image.fromarray(reference_labels(parser[1], [rgb])[0]).save(folder / "ref_labels.png")
            save_labels(folder, net, data)
            print(sid, flush=True)


if __name__ == "__main__":
    p = common(argparse.ArgumentParser())
    p.add_argument("--fit", action="store_true")
    p.add_argument("--steps", type=int, default=3400)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--checkpoint", type=str)
    main(p.parse_args())
