<p align="center">
  <img src="docs/assets/forwardrobe.svg" alt="Forwardrobe" width="434">
</p>

<p align="center">
  <strong>Garment-Aware Gaussian Avatars from a Single Image</strong>
</p>

<p align="center">
  <a href="https://kingjg.github.io/Forwardrobe/"><img src="docs/assets/project.svg" alt="Project"></a>
  <a href="https://arxiv.org/abs/2607.29106v2"><img src="docs/assets/paper.svg" alt="Paper"></a>
  <a href="#animation"><img src="docs/assets/demos.svg" alt="Demos"></a>
</p>

<p align="center">
  <a href="docs/assets/teaser.webp"><img src="docs/assets/teaser.webp" alt="Forwardrobe reconstructs 3D garments from individual photographs for animation, recoloring and virtual try-on." width="830"></a>
</p>

> **Forwardrobe** reconstructs an animatable 3D Gaussian avatar from a single photo. A separate clothing layer lets you recolor garments or transfer them between avatars for virtual try-on.

## <img src="docs/assets/animate.svg" alt="" width="34" height="26">Animation

Each pair uses the same LHM-1B avatar, motion and camera. Watch the hem as the legs move apart. The Forwardrobe demos use [the continuous skirt surface](docs/usage.md#continuous-skirts) with the learned motion model turned off.

<p align="center">
  <a href="#motion-transfer">Motion transfer</a> &nbsp;·&nbsp; <a href="#driving-videos">Driving videos</a>
</p>

<p align="center">
  <video src="demo/comparisons/floral-taiji.mp4" controls playsinline muted loop preload="metadata" width="830" aria-label="Floral dress · Taiji, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/floral-taiji.webp" alt="Taiji with a floral dress. The input is on the left. LHM-1B splits the print between the legs, while Forwardrobe keeps the hem connected." width="100%"></picture><br>
  <video src="demo/comparisons/marine-mimo1.mp4" controls playsinline muted loop preload="metadata" width="417" aria-label="Blue striped hem · MIMO 1, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/marine-mimo1.webp" alt="A cobalt blue dress with a striped hem during the MIMO 1 side step, shown with LHM-1B and Forwardrobe" width="49%"></picture>
  <video src="demo/comparisons/garden-taiji.mp4" controls playsinline muted loop preload="metadata" width="417" aria-label="Botanical print · Taiji, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/garden-taiji.webp" alt="A purple floral dress in a low Taiji stance, shown with LHM-1B and Forwardrobe" width="49%"></picture>
</p>

<p align="center">
  <video src="demo/comparisons/rose-mimo6.mp4" controls playsinline muted loop preload="metadata" width="830" aria-label="Rose gown · MIMO 6, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/rose-mimo6.webp" alt="A rose gown during the MIMO 6 running jump, shown with the input and both renders" width="100%"></picture><br>
  <video src="demo/comparisons/iris-mimo1.mp4" controls playsinline muted loop preload="metadata" width="417" aria-label="Blue floral · MIMO 1, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/iris-mimo1.webp" alt="Blue floral print during a MIMO 1 side step" width="49%"></picture>
  <video src="demo/comparisons/blush-mimo1.mp4" controls playsinline muted loop preload="metadata" width="417" aria-label="Blush print gown · MIMO 1, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="demo/previews/blush-mimo1.webp" alt="A pink gown with a patterned hem during the MIMO 1 side kick, shown with LHM-1B and Forwardrobe" width="49%"></picture>
</p>

## <img src="docs/assets/setup.svg" alt="" width="34" height="26">Setup

Tested on Linux with Python 3.12, CUDA 12.8, PyTorch 2.7 and torchvision 0.22. Install [system dependencies](docs/dependencies.md), including `nvcc` and FFmpeg.

Run these commands from the repository root. The release includes `checkpoints/labeler.safetensors`. For a source checkout, place the labeler there first.

```bash
bash scripts/setup.sh
source env.sh
python scripts/download.py
python scripts/verify.py
```

## <img src="docs/assets/terminal.svg" alt="" width="34" height="26">Quick Start

```bash
python -m forwardrobe \
  --image demo/images/floral.png \
  --motion demo/motions/side_steps.mp4 \
  --skirt-surface --compare \
  --size 1024 --output runs/floral.mp4
```

`--compare` puts LHM-1B on the left and Forwardrobe on the right. Omit it for Forwardrobe alone. The [motion model](docs/usage.md#garment-motion) is off by default.

[Motion tracks](docs/usage.md#motion-tracks) · [Garment editing](docs/usage.md#optional-edits)

### <img src="docs/assets/motion.svg" alt="" width="30" height="23">Motion transfer

After [setup](#setup), extract [LHM's motion archive](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/motion_video.tar) into the repository root. Convert each motion once.

```bash
source env.sh
for take in taiji mimo1 mimo6; do
  python scripts/motion.py "train_data/motion_video/$take/smplx_params" \
    "data/lhm_motion/$take/motion.pt"
done
```

Choose `image` and `take` from one row. The [comparisons](#animation) use two 1024 × 1024 views. Forwardrobe uses the optional [continuous skirt surface](docs/usage.md#continuous-skirts).

```bash
image=floral
take=taiji
python -m forwardrobe --image "demo/images/$image.png" \
  --motion "data/lhm_motion/$take/motion.pt" --camera "$take" \
  --skirt-surface --compare --size 1024 --output "runs/$image-$take.mp4"
```

To reuse the avatar from the [quick start](#quick-start), replace `--image "demo/images/$image.png"` with `--subject runs/floral.work/subject`.

| Image | Take | Full video | Garment | UBC Fashion ID | Preview frames |
| --- | --- | --- | --- | --- | ---: |
| [floral](demo/images/floral.png) | `taiji` | [14.7 s](demo/comparisons/floral-taiji.mp4) | Black and white floral | `915AFYiy5HS` | 3–53 |
| [marine](demo/images/marine.png) | `mimo1` | [2.5 s](demo/comparisons/marine-mimo1.mp4) | Blue striped hem | `A15VEzukScS` | 0–47 |
| [garden](demo/images/garden.png) | `taiji` | [14.7 s](demo/comparisons/garden-taiji.mp4) | Botanical print | `A1gVq1bGsKS` | 303–368 |
| [rose](demo/images/rose.png) | `mimo6` | [15.8 s](demo/comparisons/rose-mimo6.mp4) | Rose gown | `A11UTfKe+tS` | 198–253 |
| [iris](demo/images/iris.png) | `mimo1` | [2.5 s](demo/comparisons/iris-mimo1.mp4) | Blue floral | `A1TfaqtPn1S` | 0–47 |
| [blush](demo/images/blush.png) | `mimo1` | [2.5 s](demo/comparisons/blush-mimo1.mp4) | Blush print gown | `A1Oxt4PlX5S` | 0–47 |
| [bands](demo/images/bands.png) | `mimo1` | [2.5 s](demo/comparisons/bands-mimo1.mp4) | Black and white striped hem | `A16GrHceHTS` | 0–47 |

The [project page](https://kingjg.github.io/Forwardrobe/#demos) pairs the floral dress with the [black and white striped hem](demo/previews/bands-mimo1.webp). Use `image=bands` and `take=mimo1` to reproduce the second example.

The [floral dress preview](#animation) opens on the pose from [Figure 4](https://arxiv.org/pdf/2607.29106v2#page=6). Frame 3 corresponds to `00042.json` in the Taiji sequence. Frame ranges are zero-based and inclusive.

### <img src="docs/assets/driving.svg" alt="" width="30" height="23">Driving videos

After [setup](#setup), choose an `image` and a `motion` from the bundled examples. Use a new output path for each run.

```bash
source env.sh
image=plum
motion=side_sway
python -m forwardrobe --image "demo/images/$image.png" \
  --motion "demo/motions/$motion.mp4" --skirt-surface --size 1024 \
  --output "runs/$image-$motion.mp4"
```

| Image | Motion | Output | Reference ID | Driver ID | Driver frames |
| --- | --- | --- | --- | --- | ---: |
| [plum](demo/images/plum.png) | [side_sway](demo/motions/side_sway.mp4) | [Side sway](demo/results/plum.mp4) | `91+bCFG1jOS` | `91xHpayzM0S` | 0–149 |
| [mint](demo/images/mint.png) | [turn_pose](demo/motions/turn_pose.mp4) | [Full turn](demo/results/mint.mp4) | `A1f9DiUYpAS` | `A1E+sxSfPQS` | 100–249 |
| [scarlet](demo/images/scarlet.png) | [pivot](demo/motions/pivot.mp4) | [Half turn](demo/results/scarlet.mp4) | `91ODIc-gMDS` | `A1qmerAHT-S` | 227–376 |
| [pleats](demo/images/pleats.png) | [side_steps](demo/motions/side_steps.mp4) | [Side steps](demo/results/pleats.mp4) | `91FQY9XTyQS` | `A1T-Ea-FlQS` | 33–182 |
| [rose](demo/images/rose.png) | [wide_step](demo/motions/wide_step.mp4) | [Weight shift](demo/results/rose.mp4) | `A11UTfKe+tS` | `91sUrTdJbTS` | 0–149 |
| [ribbon](demo/images/ribbon.png) | [fold_arms](demo/motions/fold_arms.mp4) | [Folded arms](demo/results/ribbon.mp4) | `A1X+6J1KpJS` | `91iZ9x8NI0S` | 181–330 |

The reference images are the first frames of [UBC Fashion](https://huggingface.co/datasets/tsaiyue/ubc_fashion) videos. Each driving clip contains 150 frames. See [model and data terms](docs/dependencies.md) and [evaluation](docs/benchmark.md).

## <img src="docs/assets/citation.svg" alt="" width="34" height="26">Citation

```bibtex
@article{jin2026forwardrobe,
  title={Forwardrobe: Garment-Aware Gaussian Avatars from a Single Image},
  author={Jin, Daisheng and Wang, Shuyun and He, Ying},
  journal={arXiv preprint arXiv:2607.29106},
  year={2026}
}
```

## <img src="docs/assets/heart.svg" alt="" width="34" height="26">Acknowledgments

We thank the [LHM](https://github.com/aigc3d/LHM) team for sharing their code, pretrained models and motion sequences. Forwardrobe uses [LHM-1B](https://huggingface.co/3DAIGC/LHM-1B) to reconstruct the initial 3D Gaussian avatar.
