# Stage 1 / Stage 2: what was wrong with the samples, and what fixed it

**Date**: 2026-12-27
**Scope**: `scripts/ablations/run_real_image_rgb64.py` (Stage 1, unconditional)
and `run_real_image_rgb64_cond.py` (Stage 2, class-conditional), CIFAR-10
upsampled to 64×64.

This replaces the sample-quality conclusions of the 2026-05-07 Stage 1/2
results in [`paper_v16_baseline.md`](paper_v16_baseline.md) §6–§7 and
[`report_to_codex_stage1_stage2.md`](report_to_codex_stage1_stage2.md). Those
numbers are kept as a record of the original runs.

## Summary

The May runs reported PASS 5/5 but produced blurry colour regions with no
objects, and an amplitude range of only 35–38% of the training images. Three
separate problems were found and fixed. Colour variation is now close to that
of real images, and layout is visible. With class guidance, trucks, ships and
horses are recognisable; cats, dogs, birds and frogs are still blurry.

| Problem | Fix | Flag |
|---|---|---|
| Latent scaling drifted during training | Train and freeze the encoder/decoder first, then measure the scaling | `--ae-steps 3000` |
| No output pixel could see the whole image | Self-attention at the UNet bottleneck | `--global-attention` |
| Sampling skipped the noise levels that decide colour | Shifted cosine schedule, 1000 levels, 100 sampling steps | `--noise-schedule shifted_cosine --noise-shift 2` |

Stage 2 was also trained for class guidance but never used it. It now samples
with `--guidance-scale 3`. All of these are the defaults.

## The three problems

### 1. Latent scaling drift

The factor that scales latents to unit std was measured once, on the untrained
encoder. The encoder then kept training on the reconstruction loss. In a replay
of Stage 1 training, the scaled latent std rose from 1 to 4.17 after 48,000
steps, so the denoiser trained and sampled at the wrong noise levels. Stage 2
has the same data, head initialisation and scaling, so the same drift applies.
The original checkpoints were not measured directly.

### 2. Limited view

An output pixel depended on at most 49 px of the 64×64 field, and at least 95%
of the gradient came from within ±16 px. `UNetDenoiser(global_attention=True)`
adds zero-initialised self-attention at the 16×16 bottleneck. It is off by
default in the library, so existing checkpoints still load.

### 3. Noise schedule

A pattern that is constant over the whole image has 64×64 = 4096 times the
signal-to-noise ratio of a single cell. Image-wide colour is therefore decided
at much higher noise than detail. The linear 200-level schedule jumped past
that range on its first sampling step, and samples fell back to the average
colour, which is grey.

This can be computed without training. With an exact denoiser, the share of
the per-image colour variation that survives sampling is:

| Schedule | Sampling steps | Share kept |
|---|---|---|
| Linear, 200 levels | 50 | 22% (16% measured) |
| Linear, 200 levels | 100 | 28% |
| Shifted cosine, shift 2 | 100 | 90% |
| Shifted cosine, shift 2 | 250 | 96% |

`prototype/tests/test_noise_schedule.py` checks this property. The shift should
grow with resolution; 2 matches 32 px images upsampled to 64 px.

## Results

### Noise schedule

Every run uses two-stage training, attention, 50,000 training images, about
48,000 steps and 100 sampling steps. Only the schedule differs. No guidance.

| | Per-image colour std | Pairwise difference | Fréchet distance | Class accuracy |
|---|---|---|---|---|
| Stage 1, linear | 0.025 | 0.009 | 21.0 | – |
| Stage 1, shifted cosine | **0.105** | **0.083** | **6.9** | – |
| Stage 2, linear | 0.048 | 0.014 | 19.4 | 21% |
| Stage 2, shifted cosine | **0.110** | **0.085** | **5.8** | 27% |
| Real test images | 0.139 | 0.121 | 0.4 | 90% |

![Stage 1 samples](figures/stage1_noise_schedule.png)

*Stage 1. Rows 1–2: linear. Rows 3–6: shifted cosine. Last row: real images.*

![Stage 2 samples](figures/stage2_noise_schedule.png)

*Stage 2 without guidance, same row order. In the generated rows, columns 1–10
are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.*

### Class guidance (Stage 2, no retraining)

| Guidance scale | Class accuracy | Fréchet distance | Per-image colour std |
|---|---|---|---|
| 1 (off) | 27% | 5.8 | 0.110 |
| 2 | 43% | 4.6 | 0.122 |
| **3 (default)** | **56%** | **4.5** | 0.136 |
| 5 | 65% | 5.9 | 0.163 |

At 5, colours vary more than in real images and start to look oversaturated.

![Stage 2 guidance](figures/stage2_guidance.png)

*Guidance 1, 3 and 5, three rows each. Columns are classes, as above.*

### What did not help on its own

- **More data.** Going from 1,024 to 50,000 images with the linear schedule
  left colour variation unchanged. The benefit only showed once colour was
  corrected.
- **More sampling steps.** Going from 50 to 100 steps with the linear schedule
  moved Stage 1 colour std only from 0.021 to 0.025.

## How to read the numbers

- **Fréchet distance and class accuracy** use a small CIFAR-10 classifier
  trained for this comparison (90% test accuracy). They are not comparable with
  published Inception FID.
- **Sample size.** 1,000 samples per model, compared with 1,000 held-out test
  images. Each setting was trained once, so variation between training seeds is
  unknown.
- **PASS is a weak gate.** The scripts' five checks also passed for the grey
  linear-schedule runs above. Judge from the samples and the metrics above.
- **Saved sample grids are contrast-stretched** per image by `save_grid`, which
  hides greyness. The figures here are not stretched. The May runs were only
  saved stretched, so their true colour variation is unknown.
- **Copying.** For each stage, the ten samples closest to the training set were
  inspected; none was a copy.
- **Evaluation script.** It was a one-off and is not in the repository.

## Reproducing

Both stages together took about 40 minutes on one H100 and used 22 GB of GPU
memory:

```bash
COMMON="--dataset cifar10 --image-size 64 --train-n 50000 --epochs 31 \
  --minibatch-size 32 --hidden 128 --channels 8 --lr 1e-4 --n-samples 8 --amp \
  --checkpoint-every 10"

python scripts/ablations/run_real_image_rgb64.py $COMMON \
  --checkpoint-dir runs/stage1/ckpt --out runs/stage1/samples \
  --report-out runs/stage1/result.json --md-out runs/stage1/report.md

python scripts/ablations/run_real_image_rgb64_cond.py $COMMON \
  --checkpoint-dir runs/stage2/ckpt --out runs/stage2/samples \
  --report-out runs/stage2/result.json --md-out runs/stage2/report.md
```

For the old behaviour, add `--ae-steps 0 --no-global-attention --noise-schedule
linear --sample-steps 50`, plus `--guidance-scale 1` for Stage 2. `--resume`
refuses a checkpoint trained with a different noise schedule.
