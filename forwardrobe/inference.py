"""Reconstruct one subject, then drive the same Gaussians with an SMPL-X track."""

import argparse
import gc
import subprocess
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from . import label, parsing, pose, reconstruct, vlm
from .data import CHECKPOINTS, ROOT, WEIGHTS, read_json, write_json
from .dynamic import Forwardrobe, prepare_graph, project_frame
from .field import field_grid
from .playback import Playback
from .render import Posed, joint_matrices, load, load_avatar, rotation_lock
from .residual import Coefficients
from .seam import prepare_asset


def parse_render_args(parser):
    """Resolve the same playback options for animation and both evaluators."""
    parser.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        help="Apply the learned motion model (off by default)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Motion model weights. Supplying a path enables --dynamic.",
    )
    parser.add_argument(
        "--skirt-surface",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fit a continuous 3D skirt surface for eligible dresses and skirts",
    )
    args = parser.parse_args()
    if args.dynamic is False and args.checkpoint is not None:
        parser.error("--no-dynamic cannot be combined with --checkpoint")
    if args.dynamic is None:
        args.dynamic = args.checkpoint is not None
    if args.dynamic:
        args.checkpoint = args.checkpoint or CHECKPOINTS / "dynamic.safetensors"
        if not getattr(args, "aggregate", False) and not args.checkpoint.is_file():
            parser.error(
                f"Motion checkpoint not found at {args.checkpoint}. "
                "Pass --checkpoint PATH or run with --no-dynamic."
            )
    return args


def camera(m, height, width, side):
    k = m["K"].clone()
    edge = max(height, width)
    k[0, 2] += (edge - width) // 2
    k[1, 2] += (edge - height) // 2
    k[:2] *= side / edge
    return k


def coefficients(info):
    key = "long" if info["long_garment"] else "regular"
    if not info["use_seam_close"]:
        key = "separate"
    return Coefficients(**read_json(ROOT / "configs/inference.json")["residuals"][key])


def model(checkpoint):
    net = Forwardrobe()
    net.load_state_dict(load_file(checkpoint))
    return net.cuda().eval()


def prepare(args):
    run = args.workdir
    folder = run / "subject"
    (folder / "frames").mkdir(parents=True, exist_ok=False)
    im = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    im.save(folder / "source.png")
    im.save(folder / "frames/0.jpg", quality=98, subsampling=0)
    write_json(
        run / "manifest.json",
        {"videos": [{"id": "subject", "split": "test", "count": 1, "ref": 0, "targets": []}]},
    )
    params = argparse.Namespace(
        run=run,
        split="all",
        shard=0,
        shards=1,
        limit=None,
        force=True,
        model=WEIGHTS / "Qwen2-VL-7B-Instruct",
        batch=1,
        fit=False,
        checkpoint=args.labeler,
        size=512,
    )
    if args.profile:
        profile = vlm.normalize(args.profile.read_text())
        write_json(folder / "vlm.json", {"policy": profile})
    else:
        vlm.classify(params)
    gc.collect()
    torch.cuda.empty_cache()
    rgb = np.array(im)
    labels = parsing.parse(parsing.parser_model(), [rgb])[0]
    if not labels.any():
        raise ValueError("No foreground in the source image")
    Image.fromarray(labels).save(folder / "frames/0.png")
    people = pose.predict(pose.estimator(), [(0, rgb)])
    if not people:
        raise ValueError("No source pose. Use a full-body image with a visible torso and legs.")
    p = people[0]
    torch.save(
        {
            "pose": p["pose"][None],
            "trans": p["trans"][None],
            "betas": p["betas"],
            "K": p["K"],
            "indices": [0],
            "missing": [],
            "count": 1,
        },
        folder / "motion.pt",
    )
    gc.collect()
    torch.cuda.empty_cache()
    reconstruct.export(reconstruct.backbone(), folder)
    gc.collect()
    torch.cuda.empty_cache()
    label.main(params)
    info = prepare_asset(folder, field_grid())
    print(
        f"Seam initialization moved {info['edited_points']} of {info['garment_points']} garment points"
    )
    return folder


def motion(args):
    if args.motion.suffix == ".pt":
        track = load(args.motion)
        if args.camera:
            presets = read_json(ROOT / "configs/cameras.json")
            k = track["K"].new_tensor(presets[args.camera]).reshape(3, 3)
            k[:2] *= args.size
        elif "height" in track and "width" in track:
            k = camera(track, track["height"], track["width"], args.size)
        else:
            raise ValueError("Provide --camera or store the native width and height in the track")
        return track, k, track.get("fps", 30.0)
    if args.camera:
        raise ValueError("Use camera presets only with precomputed tracks")
    cap = cv2.VideoCapture(str(args.motion))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if min(count, fps, w, h) <= 0:
        raise ValueError(f"Invalid video {args.motion}")
    row = {
        "id": "driver",
        "path": str(args.motion),
        "count": count,
        "ref": 0,
        "targets": [],
        "fps": fps,
    }
    params = argparse.Namespace(run=args.workdir, force=True, full=True, batch=8)
    pose.estimate(row, pose.estimator(), params)
    track = load(args.workdir / "driver/motion.pt")
    print(f"Driver poses missing on {len(track['missing'])} of {count} frames")
    return track, camera(track, h, w, args.size), fps


def bind(folder, track, donor=None, color=None, *, dynamic=True):
    a = load_avatar(folder)
    a["rotation_lock"] = rotation_lock(a["centers"].device)
    if donor or color:
        from .edit import extract, recolor, transfer

        if donor:
            source = load_avatar(donor)
            source["rotation_lock"] = rotation_lock(source["centers"].device)
            a = transfer(a, extract(source))
        if color:
            recolor(a, color)
    if dynamic:
        prepare_graph(a)
    track["loc"] = {t: i for i, t in enumerate(track["indices"])}
    track["matrices"] = joint_matrices(a, track)
    return a


def reference(a, m, t, initialized=False):
    centers, weights = (
        (a["centers"], a["weights"])
        if initialized
        else (a["query_points"] + a["offset_xyz"], a["skinning_weights"])
    )
    xyz, q = project_frame(a, m, t, centers, weights, a["rotation"])
    return Posed(xyz, q, a["scaling"], a["opacity"].flatten(), a["shs"][:, 0], a["cloth"])


def playback(a, track, folder, checkpoint):
    if checkpoint is None:
        return partial(reference, a, track, initialized=True)
    config = coefficients(read_json(folder / "init.json"))
    return Playback(model(checkpoint), a, track, config)


@torch.inference_mode()
def animate(args, folder, track, k, fps):
    a = bind(folder, track, args.garment_from, args.color, dynamic=args.dynamic)
    play = playback(a, track, args.garment_from or folder, args.checkpoint)
    layer = None
    if args.skirt_surface:
        from .skirt import build_surface

        layer = build_surface(args.garment_from or folder, a, track, fps, color=args.color)
        if layer is None:
            print("Skipped skirt fitting. No suitable surface in the reference.")
        else:
            print(f"Fitted {layer.mask.numel():,} additional skirt Gaussians")
    width = args.size * (2 if args.compare else 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{args.size}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for t in range(track["count"]):
            points = play(t)
            if layer is not None:
                points = layer(points, t)
            frame = points.render(k, args.size)[0]
            if args.compare:
                base = reference(a, track, t).render(k, args.size)[0]
                frame = torch.cat((base, frame), dim=1)
            encoder.stdin.write((frame * 255).round().byte().cpu().numpy().tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--subject", type=Path, help="Reuse a prepared subject directory")
    p.add_argument(
        "--motion", type=Path, required=True, help="Video or a precomputed PyTorch track"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workdir", type=Path, help="Intermediate data, defaults to OUTPUT.work")
    p.add_argument(
        "--profile", type=Path, help="JSON garment attributes to use in place of Qwen2-VL"
    )
    p.add_argument("--labeler", type=Path, default=CHECKPOINTS / "labeler.safetensors")
    p.add_argument("--camera", choices=list(read_json(ROOT / "configs/cameras.json")))
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--compare", action="store_true", help="Render LHM on the left")
    p.add_argument("--garment-from", type=Path, help="Prepared donor subject")
    p.add_argument("--color", help="Garment RGB hex triplet")
    args = parse_render_args(p)
    if args.compare and (args.color or args.garment_from):
        p.error("The paired comparison uses an unedited subject")
    args.workdir = args.workdir or args.output.with_suffix(".work")
    if args.size < 32 or args.size % 2 or args.output.suffix.lower() != ".mp4":
        p.error("Choose an even size of at least 32 and an MP4 output")
    if args.output.exists() or args.workdir.exists():
        p.error("Choose an unused output path and work directory")
    if args.subject and args.profile:
        p.error("A prepared subject already has a garment profile")
    print("Motion model:", args.checkpoint if args.dynamic else "off (initialized skinning)")
    args.workdir.mkdir(parents=True)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    folder = args.subject or prepare(args)
    track, k, fps = motion(args)
    animate(args, folder, track, k, fps)
    print(args.output)
