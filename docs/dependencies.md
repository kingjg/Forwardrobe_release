# Installation and model sources

The reference environment was Linux x86-64, Python 3.12, CUDA 12.8, PyTorch 2.7.0a0 (NVIDIA 25.02), torchvision 0.22.0a0 and gsplat 1.5.3. The tests used NVIDIA L20X GPUs. A complete run needs CUDA, BF16 support and enough GPU memory for the pretrained models. The dataset preparation command keeps several models resident at once. Training also caches subjects and target frames.

`scripts/setup.sh` creates a virtual environment that inherits system packages. Install a working CUDA build of PyTorch and torchvision first. The script checks out exact revisions of [LHM](https://github.com/aigc3d/LHM), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), [Sapiens2](https://github.com/facebookresearch/sapiens2), [BasicSR](https://github.com/XPixelGroup/BasicSR) and [diff-gaussian-rasterization](https://github.com/ashawkey/diff-gaussian-rasterization). BasicSR is installed without its training dependencies. This project uses headless OpenCV. gsplat builds CUDA kernels on first use.

Run the commands from the project root. The default directories are `.venv`, `vendor` and `weights`. To reuse existing installations, set `FW_ENV`, `FW_VENDOR` and `FW_WEIGHTS` to their absolute paths before sourcing `env.sh`. The virtual environment must contain the compiled dependencies.

## Model files

`configs/pretrained.json` records the original URLs, sizes and SHA-256 hashes. Run `python scripts/download.py --check-only` to verify an existing installation. The LHM prior archive is also checked. VGG uses the PyTorch Hub cache. Use `--no-vlm` and a manual profile to omit Qwen2-VL for single-image inference.

| Source | Use |
| --- | --- |
| [LHM-1B](https://huggingface.co/3DAIGC/LHM-1B) and [LHM](https://github.com/aigc3d/LHM) priors | Base Gaussians, Multi-HMR, SMPL-X rig and voxel weights |
| [Sapiens2](https://huggingface.co/facebook/sapiens2-seg-0.4b) | Body parsing and mask supervision |
| [SegFormer clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | Exposed skin and footwear cues, layered hems and temporal evaluation |
| [DINOv3 ViT-B/16](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) | Reference image features |
| [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) | Garment attributes and hem classification |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity) with VGG16 | Perceptual loss and evaluation |

The [demos](../README.md#animation) include twelve UBC Fashion images, six short driving clips and seven paired animation videos. Download upstream code, body models, pretrained weights, the remaining datasets and any additional motions separately. Check each provider's terms, including [SMPL-X](https://smpl-x.is.tue.mpg.de/) and [Sapiens2](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md), before use or redistribution. Install only trusted model archives. The only bundled checkpoint is `checkpoints/labeler.safetensors`. Its SHA-256 hash is in `configs/checkpoints.json`. The downloader installs upstream dependencies. To train the optional motion model, follow [training](training.md#motion-and-appearance).

The implementation follows the [Forwardrobe paper](https://arxiv.org/abs/2607.29106v2) by Daisheng Jin, Shuyun Wang and Ying He and its technical and code supplements. The original supplement, third-party sources and original authors' model weights are not distributed here.
