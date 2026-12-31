# Inputs and controls

## Garment attributes

Qwen2-VL answers an attribute prompt and a separate question about the hem. A split-leg answer takes precedence over a contradictory continuous-hem answer. A dress or skirt enables seam closing. Midi, maxi or loose garments use a wider seam. The classifier that labels individual Gaussians is a separate network.

A flat JSON file can replace the two prompts. Pass it to `--profile` together with `--image`. Valid choices are defined in `forwardrobe/vlm.py`. Missing or unrecognized attributes map to `unknown`.

```json
{
  "lower_garment_type": "dress",
  "length": "maxi",
  "fit": "regular",
  "material": "unknown",
  "texture": "floral",
  "color": "white"
}
```

The work directory stores the source, pose, point labels, garment profile and initialized avatar. Use a new output path for each run. Inputs are decoded as RGB and rendered on white. The default canvas is 512 pixels square. Use an even value for `--size`.

## Garment motion

Animation, original-motion evaluation and motion transfer share the same switches.

| Option | Behavior |
| --- | --- |
| `--no-dynamic` (default) | Pose the initialized Gaussian centers and skinning weights with the driving skeleton. Keep the reference appearance. |
| `--dynamic` | Load `checkpoints/dynamic.safetensors` and apply learned garment deformation, skinning and appearance updates. |
| `--checkpoint PATH` | Load a [trained motion model](training.md#motion-and-appearance) from another path. This implies `--dynamic` and conflicts with `--no-dynamic`. |
| `--skirt-surface` | Fit a continuous skirt surface in either mode. Omit this flag or pass `--no-skirt-surface` to skip the fit. |

The garment labeler and the motion model use separate weights. During single-image inference, `--labeler` selects the garment labeler. In `forwardrobe.prepare`, `--checkpoint` selects the labeler for dataset preparation.

## Motion tracks

The examples below reuse the avatar from the [quick start](../README.md#quick-start).

For driving videos the pose estimator selects the highest-confidence detection in each frame. Missing poses use the nearest detected frame. The first frame must contain a detectable person. The optional motion model uses a centered 15-frame window with seven frames of lookahead.

For LHM's [example motions](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/motion_video.tar), convert the numbered JSON files from the desired take. The converter checks that frame indices are contiguous.

```bash
python scripts/motion.py train_data/motion_video/taiji/smplx_params data/lhm_motion/taiji/motion.pt
python -m forwardrobe --subject runs/floral.work/subject --motion data/lhm_motion/taiji/motion.pt \
  --camera taiji --skirt-surface --compare --size 1024 --output runs/taiji.mp4
```

Fixed camera presets are provided for `taiji`, `mimo1`, `mimo2`, `mimo6` and `nezha`. Use the matching name for each take. Tracks from a driving video carry their original dimensions and frame rate, so they need no preset.

## Continuous skirts

`--skirt-surface` adds a continuous surface to the posed garment before rasterization. It uses the same subject directory with or without the learned motion model and requires no additional weights.

```bash
python -m forwardrobe --subject runs/floral.work/subject --motion data/lhm_motion/taiji/motion.pt \
  --camera taiji --skirt-surface --output runs/taiji-skirt.mp4
```

The fit uses the source image, parsing labels and reference pose. It interpolates two settings in [skirt.json](../configs/skirt.json) from leg extension over the full driving clip. The renderer depth-sorts the new Gaussians together with the body. The fitted pattern can change the apparent size or contrast of small motifs. The back and folds hidden in the source are estimated.

The lower rings follow the leg guides. At wide steps the fit rounds the outer corners, keeps the lining inside the opening and fades exposed remnants of the original hem. A high kick lets the raised side of a short skirt slide up the thigh. A long skirt can draw support from both calves. The fitted hem can be narrower than a flared or translucent skirt in the source. These changes operate on 3D positions, covariance and opacity before rasterization.

Separate legs and references with too little visible fabric use ordinary playback. The command reports whether it fitted a surface. A prepared subject needs its original `source.png`, `ref_labels.png` and `motion.pt` for the fit. With `--garment-from` these come from the donor.

## Optional edits

```bash
python -m forwardrobe --subject runs/floral.work/subject --motion demo/motions/turn_pose.mp4 \
  --color 264c8a --output runs/blue.mp4
python -m forwardrobe --subject runs/floral.work/subject --motion demo/motions/turn_pose.mp4 \
  --garment-from runs/donor.work/subject --output runs/transfer.mp4
```

Recoloring scales a requested RGB color by the estimated garment luminance. Transfer requires matching LHM template indices. It retains the recipient rig and estimates newly exposed limb regions from nearby visible samples. Occluded skin, fingers and garment intersections can be inaccurate. These optional edits are excluded from the benchmark.
