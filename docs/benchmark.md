# Evaluation

## Release configuration

By default, the renderer uses the initialized Gaussian centers and skinning weights. The [gallery](../README.md#animation) also enables `--skirt-surface`. Neither configuration loads the optional motion model.

These runs use the same 248 UBC Fashion test videos, cached subject assets and 2,480 RGB targets at 512 × 512. The surface fit succeeded on 245 videos. All three fallbacks are included.

| Configuration | PSNR (dB) ↑ | Garment PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| LHM-1B | 22.392 | 16.515 | 0.90975 | 0.06441 |
| `--no-dynamic` | 22.362 | 16.379 | 0.90957 | 0.06514 |
| `--no-dynamic --skirt-surface` | 22.407 | 16.473 | 0.90996 | 0.06439 |
| `--dynamic` | 22.675 | 16.982 | 0.91142 | 0.06387 |
| `--dynamic --skirt-surface` | 22.669 | 16.987 | 0.91157 | 0.06335 |

With the skirt surface enabled, disabling the motion model reduced PSNR by 0.262 dB and garment PSNR by 0.514 dB. The difference in full-image PSNR between the gallery configuration and LHM-1B was +0.015 dB (paired 95% interval [−0.002, +0.033]).

To run the first three rows, prepare the [test split](#reproduce-a-split) and run the following command.

```bash
python -m forwardrobe.evaluate --run runs/test --no-dynamic --skirt-surface
```

The JSON keys are `lhm`, `init` and, when requested, `skirt_surface`. The `ours` key appears only when the motion model runs. The `skirt_surface` entry applies the surface to the active configuration. The summary compares the final entry against each preceding method. Use separate output directories for different modes.

## Full-model benchmarks

The remaining tables use the trained motion model. Its checkpoint is separate from this release. The commands below assume you have [trained the model](training.md#motion-and-appearance) and placed it at `checkpoints/dynamic.safetensors`. Alternatively, pass `--checkpoint PATH` to the evaluators.

One model and a fixed set of inference coefficients were selected on 48 UBC Fashion and 58 usable Penn Action validation clips. Selection included eight finalists. The leading validation scores were 0.42537 and 0.42514, with a paired 95% confidence interval of [−0.03536, 0.02917] for the difference. This is a close selection. The clips are disjoint by video ID. Identity disjointness is unknown.

## Original motion

The comparison uses the same LHM-1B reconstruction, source shape, estimated motion, intrinsics, camera crop and gsplat renderer for all methods. It excludes face enhancement. We restore the upstream orientation constraint on 1,097 body Gaussians at inference. A separate 12-frame check against the native renderer found no RGB channel difference above 1/255.

Frame zero is the reference. The table averages ten equally spaced non-reference frames per video, then averages videos. The square canvas is 512 pixels wide. Background pixels are white. Garment PSNR uses a Sapiens2 target mask. LPIPS uses VGG. The interval is a paired bootstrap over videos with 10,000 draws. Each cell with two values lists LHM first and Forwardrobe second.

| Dataset | Scored / attempted | PSNR (dB) | Δ PSNR (95% CI) | Garment PSNR | SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UBC Fashion | 248 / 248 | 22.392 → 22.675 | +0.283 [+0.254, +0.315] | 16.515 → 16.982 | 0.90975 → 0.91142 | 0.06441 → 0.06387 |
| Penn Action | 996 / 1068 | 15.113 → 15.245 | +0.132 [+0.123, +0.142] | 10.854 → 11.242 | 0.83922 → 0.84054 | 0.17381 → 0.17297 |
| DAVIS | 25 / 31 | 16.127 → 16.100 | -0.027 [-0.088, +0.028] | 12.639 → 12.812 | 0.84652 → 0.84663 | 0.16401 → 0.16519 |
| NeuMan | 6 / 6 | 15.662 → 15.917 | +0.256 [+0.191, +0.328] | 6.987 → 7.407 | 0.89824 → 0.90147 | 0.14505 → 0.14510 |

All 78 primary failures were missing source poses. Lowering the detection threshold and retrying camera orientation recovered 49 Penn Action videos and one DAVIS video in a separate diagnostic. The table excludes these retries. Pose gaps in otherwise usable videos are filled by nearest detected pose. The ground-truth video supplies motion and scoring targets. Body parameters and target garment masks are estimates.

## Temporal measurements

The temporal benchmark covers 165,733 non-reference frames. It uses a fixed padded camera and SegFormer labels. A 17-sample lower-garment profile is measured on a 470-pixel canvas. Position error uses valid profiles shared across the compared methods. Lower IoU uses visible lower garments. Uncovered area is the fraction of an eroded lower-garment mask where rendered alpha is below 0.5. Warp error is the absolute difference of RGB residuals after alignment with forward-backward checked target flow. Metrics have different valid supports.

| Dataset | Lower IoU ↑ | Uncovered ↓ | Profile MAE in pixels ↓ | Warp error ↓ |
| --- | ---: | ---: | ---: | ---: |
| UBC Fashion | 0.8570 → 0.8696 | 0.0245 → 0.0172 | 3.571 → 3.260 | 0.03148 → 0.03032 |
| Penn Action | 0.4954 → 0.5033 | 0.2040 → 0.1887 | 21.356 → 21.427 | 0.05581 → 0.05355 |
| DAVIS | 0.5403 → 0.5369 | 0.1305 → 0.1231 | 21.991 → 22.865 | 0.08374 → 0.08124 |
| NeuMan | 0.3590 → 0.3446 | 0.0623 → 0.0608 | 15.242 → 16.318 | 0.11078 → 0.10077 |

On UBC, 239 of 248 clips improved in PSNR. On Penn Action, 842 of 996 improved. The model reduces uncovered area and warp error across all four sets. The confidence intervals for changes in profile acceleration include zero on UBC and Penn Action. The two small sets have worse mean profile position error. Fine texture can be softer than LHM.

The DAVIS full-image PSNR difference is small and its interval includes zero. LPIPS regresses by 0.00117 [0.00063, 0.00181]. The dominant error is foreground extending into the reference background. In a diagnostic with the position residual disabled, PSNR increased from 16.100 to 16.153 while garment PSNR fell from 12.812 to 12.657. The published settings remain fixed across datasets.

## Reproduce a split

See [data preparation](training.md) for UBC and Penn Action. To prepare [DAVIS 2017](https://davischallenge.org/davis2017/code.html) and [NeuMan](https://github.com/apple/ml-neuman), put the DAVIS trainval 480p and NeuMan dataset archives in `data/robust/davis.zip` and `data/robust/neuman.zip` and run `python scripts/convert.py davis neuman`. Penn Action boxes are expanded by 1.4. DAVIS and NeuMan use annotated instances to isolate the actor.

```bash
source env.sh
python scripts/manifest.py test --run runs/test
python -m forwardrobe.prepare --run runs/test --dense
python -m forwardrobe.evaluate --run runs/test --dynamic --motion --flow
```

Use `penn_test`, `davis` or `neuman` in place of `test` for other splits. The default results go to `evaluation-init/` and the learned model writes to `evaluation/`. Both write a `summary.json` file alongside per-video records. The `--skirt-surface` flag appends `-skirt-surface` to the directory name. The evaluator includes the initialization-only control. For multi-GPU processing use one process per device with `--shard i --shards N` on both commands. Once all shards have finished, add `--aggregate` to the same evaluation command without sharding.

## Driving motions

Prepare the five [LHM tracks](usage.md) under `data/lhm_motion/<name>/motion.pt`. The fixed subset contains 24 long or loose skirts and dresses, 24 regular skirts and dresses, six shorts and six pairs of trousers. Use the same output folder for both splits.

```bash
python -m forwardrobe.transfer --run runs/test --dynamic --protocol --output runs/transfer
python -m forwardrobe.transfer --run runs/penn_test --dynamic --protocol --output runs/transfer
python scripts/transfer_stats.py runs/transfer
```

To evaluate transfer without the motion checkpoint, replace `--dynamic` with `--no-dynamic` and use a new output directory. The summary script reads the active methods from the results. With `--skirt-surface` it compares the surface to the corresponding result without the surface.

The probes are fixed by the undeformed skeleton. The hem probe spans 77.5–97.5% of estimated neutral garment length and 23–77% of the distance between the legs. Wide steps are the upper quartile of projected leg separation for a take. The five drives are averaged within subject before bootstrapping. These measures describe coverage and edge shape. There is no paired target image for a transferred motion.

The 300 tracks contain 85,680 frame times. Aggregated across the five drives, the wide-step hem gap ratio changes as follows. Confidence intervals use 10,000 paired resamples of source videos.

| Group | Sources | LHM | Forwardrobe | Difference in percentage points (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| All skirts and dresses | 48 | 21.32% | 0.64% | −20.68 [−29.21, −13.03] |
| Long or loose | 24 | 37.46% | 1.04% | −36.42 [−49.23, −24.13] |
| Regular | 24 | 5.18% | 0.24% | −4.94 [−10.12, −1.51] |

Improved coverage has a cost. On long or loose garments, the silhouette roughness score increases from 0.01861 to 0.02187 and high-frequency luminance energy decreases from 0.01010 to 0.00920. The probe can also register deliberate slits and self-occlusion.

## Continuous skirts

Enable the surface in the evaluation commands and keep the output in a separate directory.

```bash
python -m forwardrobe.evaluate --run runs/test --dynamic --motion --flow --skirt-surface
python -m forwardrobe.transfer --run runs/test --dynamic --protocol --size 1024 --skirt-surface --output runs/transfer-skirt-surface
python -m forwardrobe.transfer --run runs/penn_test --dynamic --protocol --size 1024 --skirt-surface --output runs/transfer-skirt-surface
python scripts/transfer_stats.py runs/transfer-skirt-surface --skirt-surface
```

The surface adds no learned weights. Its fitting and edge parameters were chosen on 100 development and 48 validation videos from UBC Fashion. Test videos are disjoint by video ID. The four examples matched to Figure 4 are separate visual checks.

On the 248 UBC test videos, 245 references supported a fit. The other three used ordinary playback and remain in the averages. The original-motion comparison covers 2,480 RGB targets and 94,356 non-reference frame times.

| Original motion | Motion model | Motion model + surface |
| --- | ---: | ---: |
| PSNR (dB) ↑ | 22.675 | 22.669 |
| Garment PSNR (dB) ↑ | 16.982 | 16.987 |
| SSIM ↑ | 0.91142 | 0.91157 |
| LPIPS ↓ | 0.06387 | 0.06335 |
| Lower IoU ↑ | 0.86965 | 0.87072 |
| Uncovered ↓ | 1.719% | 1.770% |
| Profile acceleration MAE (px/frame²) ↓ | 1.102 | 0.833 |
| Warp error ↓ | 0.03032 | 0.02866 |

The paired 95% interval for the PSNR difference is [−0.017, +0.004] dB. The surface reduces temporal errors and can lose coverage on loose, pleated or translucent hems. Omit `--skirt-surface` for separate legs or when preserving fine print is more important than smoothing a large opening.

For a fitted reference, the transfer evaluator inspects two discs of radius 18 cm at the lower ends of the leg guides. All methods use the same locations. At 450 samples per metre, a thin projection is a foreground sample outside an 11 × 11 elliptical opening followed by a 5 × 5 dilation. Both alpha and visible cloth use a 0.5 threshold. `rim_cloth_rate` counts frames with at least 12 such cloth samples across the two discs. `rim_rate` also counts other foreground projections. Image morphology is used only for measurement. Narrow folds, fingers and footwear can affect these scores. Evaluate alongside coverage and visual examples.

On the fixed 48-skirt subset at 1024 × 1024, all references supported a surface. Each row averages the five drives per source before averaging across sources. The intervals are paired and use percentage points for rates. The earlier driving-motion table uses 512 × 512. The two resolutions sample the same geometry at different pixel densities.

| Metric | Motion model | Motion model + surface | Change (95% CI) |
| --- | ---: | ---: | ---: |
| Frames with a thin cloth projection ↓ | 14.49% | 2.31% | −12.18 [−16.22, −8.38] |
| Frames with any thin projection ↓ | 15.92% | 6.57% | −9.35 [−14.49, −4.24] |
| Wide-step hem gap ↓ | 0.748% | 0.002% | −0.746 [−1.167, −0.398] |
| Silhouette roughness ↓ | 0.02236 | 0.01912 | −0.00324 [−0.00465, −0.00203] |

The 12 separate-leg controls skipped fitting on all 60 tracks. Thin projections can remain around footwear, translucent hems and small folds. The transfer measurements have no paired ground truth.
