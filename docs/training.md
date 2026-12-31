# Training

The labeler uses 100 UBC Fashion references. The motion model uses those 100 videos and 190 Penn Action videos. Both phases train on the same video IDs with different frame lists. The lists in `configs/splits` contain zero-based targets and frame counts. Frame zero is reserved for the source image. The two motion phases use 7,281 and 9,158 target frames respectively.

## Data

1. Put the original [UBC Fashion](https://huggingface.co/datasets/tsaiyue/ubc_fashion) MP4 files under `data/ubc`. Keep the original filenames.
2. For [Penn Action](https://dreamdragon.github.io/PennAction/), the converter reads the [Parquet metadata and uncompressed frame archives](https://huggingface.co/datasets/dronefreak/Penn-Action/tree/7f316373c04c2fcbcc5eaf269554544e241ed835). Place `train.parquet`, `test.parquet`, `train-*.tar` and `test-*.tar` under `data/robust/penn`. Run `python scripts/convert.py penn --workers 4`. This writes 512-pixel FFV1 crops under `data/tracks`.
3. The manifest builder resolves video IDs and checks frame counts. Use a new run directory for each manifest. If using different video files, use `python -m forwardrobe.data --help` to create a seeded split.

## Gaussian labeling

```bash
source env.sh
python scripts/manifest.py labeler --run runs/labels
python -m forwardrobe.prepare --run runs/labels --labeler-only
python -m forwardrobe.label --run runs/labels --fit --steps 3400
```

The labeler projects DINOv3 features and segmentation cues from the source and two canonical views. Two graph updates use eight nearest neighbors per Gaussian. The mask loss combines binary cross-entropy, Dice loss and a consensus term. The saved weights are in `runs/labels/labeler.safetensors`. The following commands use this file. To use the release labeler instead, change the checkpoint path to `checkpoints/labeler.safetensors`.

## Motion and appearance

```bash
python scripts/manifest.py train1 --run runs/train1
python -m forwardrobe.prepare --run runs/train1 --preset spread --checkpoint runs/labels/labeler.safetensors
python -m forwardrobe.train --run runs/train1 --output runs/phase1

python scripts/manifest.py train2 --run runs/train2
python -m forwardrobe.prepare --run runs/train2 --preset inference --checkpoint runs/labels/labeler.safetensors
python -m forwardrobe.train --run runs/train2 --phase 2 --initial runs/phase1/dynamic.safetensors \
  --output runs/phase2
```

Phase one trains the static color head for 5,000 steps, the dynamic branches for 35,000 and the joint model for 10,000. Phase two restarts AdamW and trains jointly for another 20,000 steps with cosine decay. Each step accumulates gradients over two sampled frames. Fashion video sampling probabilities are 0.68 and 0.37. Sports clips are sampled uniformly by action, then by video. The later phase adds targets from underrepresented poses and uses the final hem profile. Loss coefficients and seeds are in `configs/training.json`.

Use `--steps 4` to exercise the three stages on a small run. Set `--avatars` and `--cache` to reduce GPU cache sizes. Resume an interrupted phase with the same arguments and `--resume`. Training checkpoints include optimizer and sampler state. The motion model is optional. To enable it after training, pass `--dynamic --checkpoint runs/phase2/dynamic.safetensors` to animation or evaluation. Keep the garment labeler available for new subjects.

The motion model used in the [full-model benchmarks](benchmark.md) was trained before the LHM body-orientation constraint was restored in evaluation. The train and evaluation paths preserve that distinction. Predicted labels and body poses introduce noise. CUDA scatter reductions, mixed precision, batching and upstream model versions can affect exact results.
