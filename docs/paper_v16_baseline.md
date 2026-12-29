# VOD: A Type-B Substrate-Shared Diffusion Model — from Synthetic Chladni to Real-Image RGB64 with Class Conditioning

**Status**: v16 baseline (2026-05) + Stage 1 (RGB64) + Stage 2 (class cond), revised 2026-12-28

> **Revision note, 2026-12-28.** The abstract, §1.4, §2.7 and §6–§9 now report
> the December Stage 1/2 runs. The May runs passed the scripts' checks but
> produced blurry colour regions; §6.3 keeps their key numbers for comparison.
> Details: [`stage1_stage2_fixes.md`](stage1_stage2_fixes.md). The v16 Chladni
> results (§5) were not re-examined.

---

## Abstract

We present **VOD** (Visual Output Diffusion), a *type-B substrate-shared*
multimodal diffusion architecture in which a single shared entropy field
`U(t, y, x, c)` is sampled by one diffusion process and projected to
per-modality views by 1×1 decoder heads. This contrasts with type-A latent
diffusion (e.g. Stable Diffusion / LDM) that compresses each modality
through a dedicated VAE and with type-C designs (e.g. Sora) that route
modalities through separate encoders into a shared backbone. The substrate
is intentionally minimal — pixel-aligned, no token vocabulary, no separate
VAE — to test whether a single shared field admits stable diffusion
training.

We validate VOD on the **Chladni blocky-scattering** synthetic task: a
distribution of 16×16 ±1 tile patterns whose canonical descriptor space is
known. After 1500 epochs of training (≈8 minutes on a single H100), our
final model **v16** achieves PASS on all five verdict checks of the
prototype's evaluation suite, with `descriptor_distance(trained_sample,
train_reference)=0.43` versus 6.93 for the untrained baseline (a 6.5×
gap), 100% finite-ratio outputs, amplitude range 1.38 (versus the
training distribution's 2.00), and visually sharp blocky structure that
matches the training reference.

The result is achieved through a **bundle of fifteen orthogonal fixes**
(`A`–`S'`), each tied to a literature recipe: latent normalization
(Rombach et al. 2022, "scaling factor 0.18215"), zero-terminal-SNR
v-prediction (Lin et al. 2023), EMA-of-weights for sampling (Karras et
al. 2022 EDM), auxiliary weak decoder for posterior collapse (He et al.
2019), and DCT-II orthogonal field-feature lift before the encoder
(novel — required to escape the structural redundancy of a `Linear(1, C)`
encoder on scalar-input tasks).

We document the full forensic chain that led from a non-converging v8
to v16, and codify a five-gate **CPU preflight protocol** that catches
design-quality failures before GPU training launches. The framework is
open and the v16 checkpoint is released as the project baseline.

We then move the same substrate to **real images** (CIFAR-10 RGB upsampled to
64×64, no external pretrained components). This needed new heads and changes to
the diffusion training:

* **Heads**: small learned convolutions replace the hand-crafted DCT lift, and
  are trained and frozen before the diffusion model.
* **Diffusion**: the latent scaling is measured after freezing, the denoiser
  gets self-attention at its bottleneck, and a shifted cosine schedule replaces
  the linear one, which skipped the noise levels that decide image-wide colour.

Distances below are Fréchet distances in the features of a small CIFAR-10
classifier, on 1,000 samples. They are not comparable with published FID; real
test images score 0.4.

* **Stage 1 (§6), unconditional**: distance 4.7, against 21.0 with the linear
  schedule. Per-image colour variation is 0.121, against 0.139 for real images.
* **Stage 2 (§7), class-conditional**: with classifier-free guidance 3, a
  classifier recognises the requested class in 56% of samples (chance 10%, real
  images 90%), at distance 4.5.

Cars, ships and some animals are recognisable, but samples are still blurry and
clearly worse than real images. The blur comes mainly from the enlarged 32 px
training images (§6.6). We have not compared VOD with a type-A or
type-C model of equal size, and only images have been tested on real data.

---

## 1. Introduction

### 1.1 Motivation: substrate-shared multimodal generation

Generative diffusion models for images, video, and audio now dominate the
synthesis literature. Yet the dominant designs fall into two families:

* **Type A — modality-private latents** (LDM/Stable Diffusion): each
  modality has a dedicated VAE compressing inputs into a private latent
  space, on which a shared diffusion U-Net operates.
* **Type C — modality-private encoders into a shared backbone**
  (Sora, LPM 1.0): each modality is routed through its own encoder
  network, which then queries a shared transformer backbone via attention.

Both designs treat modalities as fundamentally distinct streams that share
*compute* but not *representation*. We ask: is there a third option —
**type B**, where a single physical-coordinate field carries all
modalities, projected by 1×1 maps?

This question is not new in spirit (cf. neural fields, INRs), but to our
knowledge no prior work isolates the diffusion-training stability
properties of such an architecture. The present work is one such study.

### 1.2 The Chladni task

To isolate diffusion-training questions from data-distribution complexity,
we deliberately use a **synthetic task**: the *Chladni blocky-scattering*
distribution. Each sample is a 16×16 image obtained by tiling a random
±1 pattern into 4×4 blocks (`tile=4`). The canonical descriptor space
(amplitude, phase, frequency, compression, salience, SNR) is known and
forms the basis of our quantitative evaluation. Although the data is
trivial in absolute complexity (≈4-bit per tile, ≈4×4 = 16 binary
DOFs), it suffices to expose every diffusion-training bug we encountered.

### 1.3 The lineage

The paper documents the fifteen-fix evolution from `v1` (toy proof-of-
concept, ≈524K params) through `v16` (8.4M-param baseline, 1500-epoch
H100 training, full Codex-five-criteria PASS). Each fix is grounded in a
specific literature recipe; we list them in §3 and ablate the most
consequential subset in §5.

### 1.4 Contributions

1. **A working type-B substrate diffusion model** with public baseline
   checkpoint and full reproduction script (`run_unconditional_fidelity_v16.py`).
2. **A documented fifteen-fix lineage** from non-converging v8 to
   PASS-5/5 v16, each fix cited to its origin literature.
3. **A CPU preflight protocol** (four/six sanity gates) that catches
   design-quality failures before GPU training, eliminating the most
   common form of wasted compute.
4. **A forensic taxonomy** of three latent-diffusion failure modes —
   encoder posterior collapse, latent-normalization mismatch, and
   small-timestep noise prediction collapse — together with the
   corresponding fix recipes from the literature.
5. **Stage 1 — RGB 64×64 transfer** (§6): the substrate generates real-image
   content without external VAE/CLIP/SD components, once the DCT lift is
   replaced by learned convolutions and three training defects are fixed. We
   document the defects, the failed head designs that the preflight protocol
   caught before GPU launch, and a tuning study.
6. **Stage 2 — class conditioning** (§7): an
   `nn.Embedding(num_classes+1, time_dim)` on the time-embedding path, with
   condition dropout and classifier-free guidance, gives 56% class accuracy
   at guidance 3.

---

## 2. Related work

### 2.1 Latent diffusion and the scaling factor

Rombach et al. (2022) [LDM] introduced training a diffusion U-Net on a
*pre-trained, frozen* VAE latent space. To make the latent statistics
match the schedule's assumed `N(0, I)` prior, the latent is divided by a
fixed empirical standard deviation — `0.18215` in the public Stable
Diffusion checkpoint. The scaling factor is computed once on a held-out
set and **frozen** for the entire diffusion training. Our **Fix P**
adopts the fixed factor, but v16 and the May Stage 1/2 runs kept training the
encoder after measuring it. Stage 1/2 now follow the full recipe: the encoder
and decoder are trained and frozen before the factor is measured.

### 2.2 Karras EDM and the noise-schedule axis

Karras et al. (2022) [EDM] separate diffusion design choices into noise
schedule, network preconditioning, training loss, and sampling — and
parametrize each via `sigma_data`, the data standard deviation. A
correctly-aligned `sigma_data` is required for the loss to be well-scaled
across timesteps. Our **Fix Q** is the discrete analogue (DDPM →
zero-terminal-SNR rescale + v-prediction) recommended by Lin et al.
(2023).

### 2.3 Common diffusion noise schedules are flawed

Lin et al. (2023) [arXiv:2305.08891, WACV 2024] showed that the standard
DDPM noise schedule does not enforce `α_T ≈ 0` strictly, leaving a
training/inference mismatch at small timesteps. In our v10 forensic
analysis, this manifested as `noise_pred MSE = 36.5` at `t=1` — over
36× worse than predicting zero noise (the random-prediction baseline).
Their three-part recipe — (i) rescale schedule to `α_bar[T-1] = 0`,
(ii) train with v-prediction, (iii) sampler always start from
last timestep — is our **Fix Q**.

A separate problem appears at higher resolution. Image-wide structure is
averaged over many pixels, so it survives to much higher noise than detail does,
and the schedule has to be shifted accordingly (Hoogeboom et al. 2023). Stage
1/2 use a cosine schedule (Nichol & Dhariwal 2021) with such a shift (§6.3).

### 2.4 Posterior collapse in latent generative models

He et al. (2019) [aggressive inference], Razavi et al. (2019) [δ-VAE],
and Mathieu et al. (2019) [disentangled VAEs] all attack the
phenomenon where, in a multi-channel latent, some channels carry no
mutual information with the input — they collapse. Our **Fix R**
(auxiliary weak decoder) is a small port of the He et al. recipe.

### 2.5 The Linear(1, C) encoder pitfall

Our v11–v15 lineage encountered a structural failure mode: a
`nn.Linear(1, C)` encoder, when fed a single-channel scalar field,
produces `C` channels that are by construction scaled-and-biased copies
of the same scalar. Channel correlation is then ≈ 1 by construction,
no soft penalty can manufacture independent information. This is implicit
in the classical scale-space and ICA literatures (Bell & Sejnowski 1995;
Lindeberg 1994 [scale-space]); we make it explicit and resolve it in
our **Fix S'** by lifting the scalar input through a 2D DCT-II
orthogonal basis before any learnable Linear projection.

### 2.6 SD VAE encoder first-stage (Stage 1)

The Stable Diffusion VAE encoder (Rombach et al. 2022, public weights
inspected via [madebyollin notes](https://gist.github.com/madebyollin/ff6aeadf27b2edbc51d05d5f97a595d9))
maps RGB to a 4-channel latent through a stack that *begins* with a
3×3 conv from 3 to 128 channels — **not** a 1×1 lift. The 3×3 spatial
window is what lets the encoder learn local RGB combinations. Our
**Stage 1** (§6) is a scaled-down version of this first stage:
`Conv2d(3, 64, k=3, p=1) → SiLU → Conv2d(64, C, k=1)`, learned from
scratch, no spatial downsample, no pretrained weights. The choice of
`64` (not 128) is for compute economy at this scale.

### 2.7 Classifier-free guidance and condition dropout

Ho & Salimans (2022) introduced *classifier-free guidance* (CFG): train
a single diffusion model with a probability-`p` chance of replacing the
condition with a null token, so at inference one can interpolate
between conditional and unconditional predictions. Our **Stage 2** (§7)
trains with the same condition dropout, `p=0.1`, and samples with guidance
scale 3 (§7.3).

---

## 3. Method

### 3.1 Architecture overview

The substrate is the function `U: (t, y, x, c) → ℝ` represented as a
discretized tensor of shape `(B, T, H, W, C)`. In our setup:

| dim | size | meaning |
|-----|------|---------|
| `B` | minibatch (256) | data batch |
| `T` | 1 | temporal slot (Fix K static fold; see §3.4) |
| `H, W` | 16 | spatial grid |
| `C` | 8 | substrate channels |

Per-modality projection happens at the boundary:

* **Encoder** `enc_image: ℝ → ℝ^C`. In v16 this is `FieldLift(K=8) +
  per-channel scale/bias` (see §3.5).
* **Decoder** `dec_image: ℝ^C → ℝ`, a `nn.Linear(C, 1)`.

The interior denoiser is a small spatial U-Net over `(H, W)` with one
1-D temporal-axis convolution at the bottleneck. Total trainable
parameters: 8.4M.

### 3.2 The Chladni training distribution

Each training sample is built by `build_blocky_scattering_batch` with
`tile=4, size=16, frames=8` and `temporal_mode='static'` (so the video
view is just the image broadcast `T` times — see Fix A below). The
sampling family covers ≈2¹⁶ ≈ 65 K possible sign patterns. We use
`train_n=2048` random samples per training run.

### 3.3 The fifteen-fix bundle

We enumerate the fixes in order of historical introduction. Each name
ties to a published recipe; each is independently ablatable.

| Fix | Recipe | Ref |
|-----|--------|-----|
| A | force `video = image.broadcast(T)` to kill flicker artifacts | (project-internal) |
| B | EMA-tracked latent stats `μ, σ` for normalization | DDPM convention |
| C | batched encode/decode (no per-sample Python loop) | engineering |
| D | detach latent before diffusion loss (avoid posterior collapse via shortcut) | LDM convention |
| E | ε-prediction default | DDPM (Ho et al. 2020) |
| F | cosine LR schedule | Loshchilov & Hutter 2017 |
| G | bf16 autocast + cudnn.benchmark | engineering |
| H | minibatch SGD loop | engineering |
| I | periodic checkpoint + `--resume` | engineering |
| J | dataset on CPU (pinned), per-mb `to(device)` | engineering |
| K | static-T fold (`LATENT_T=1` monkeypatch when video is static) | observed via tensorearch temporal-* analysis |
| L | cosine `eta_min` raised from `lr × 0.01` to `lr × 0.1` | empirical (avoid narrow-basin trap) |
| M | weight decay raised 10× to `1e-3` | empirical |
| N | EMA-of-weights for sampling | EDM (Karras et al. 2022) |
| O | epoch budget reduced to 1500 (forecast plateau) | empirical |
| **P** | **fixed scaling factor** (LDM-style) | **Rombach et al. 2022 (LDM)** |
| **Q** | **zero-terminal-SNR + v-prediction + sampler-start-at-T** | **Lin et al. 2023** |
| **R** | **auxiliary weak decoder** | **He et al. 2019** |
| **S'** | **DCT-II 2D orthogonal field lift** before encoder | **classical scale-space + this work** |

(Fixes `R'`, `R''`, `R'''`, `R*`, `R**` were intermediate dead ends —
deeper weak decoders, channel-variance-floor penalties, per-channel
auxiliary decoders, and weight-magnitude floors all *regressed* the
posterior collapse probe. They are listed in our supplementary ablation.)

### 3.4 Fix K: static-T fold

Tensorearch [temporal-couple] analysis of the trained NativeVOD latent
revealed that, under Fix A (which forces `video = image.broadcast`),
the spatiotemporal field has `slow_mode_fraction = 0.844` and
`h_uv_coupling_mean = 0`, indicating that the temporal axis carries no
information by construction. Yet the substrate's encoder broadcasts the
image across `LATENT_T = 8` frames before the diffusion loop, causing
the spatial U-Net to compute the same spatial convolutions eight times
per step. Fix K monkeypatches `vod_minimal.native.LATENT_T = 1` (a
call-site change, not a substrate edit), folding the redundant 8-frame
forward into a single-frame forward. GPU peak memory drops from 7.5 GB
to 1.0 GB without touching the substrate definition.

### 3.5 Fix S': DCT-II orthogonal field lift

The default `enc_image: nn.Linear(1, C)` produces

```
u_c(y, x) = w_c × image(y, x) + b_c
```

— `C` channels that are scaled-and-biased copies of the same scalar
field. Channel correlation is structurally ≈1 (we measured `max=0.992,
mean=0.81` in v15 forensic). No downstream loss can manufacture
mutually-informative channels.

**Fix S'** replaces the Linear(1, C) encoder with a *non-trainable
2D DCT-II basis* convolved over a 3×3 neighborhood. We pick the eight
lowest-frequency DCT pairs (sorted by `(u+v, u, v)` frequency index),
yielding an 8-channel lift whose basis functions are orthogonal by
construction (`max gram off-diagonal ≈ 1.8e-8`). After the lift, a
per-channel learnable scale and bias allow channel-level affine
adjustment but no cross-channel mixing — so orthogonality survives
training.

The intermediate v15 attempt — eight hand-crafted features
`[I, smooth3, smooth5, I − smooth3, sobel_x, sobel_y, laplacian,
local_energy]` — failed because these features are themselves highly
correlated on the Chladni distribution (`max corr = 0.992` after
training). The orthogonal-by-construction DCT basis was required.

### 3.6 The CPU preflight protocol

Before every GPU launch, we run a four-gate CPU sanity check:

| Gate | Threshold | Catches |
|------|-----------|---------|
| 1 | DCT feature self-correlation: `max < 0.1`, `mean < 0.03` | non-orthogonal lift basis |
| 2 | encoded channel correlation: `max < 0.7`, `mean < 0.4` | redundant latent (anti-collapse OK) |
| 3 | latent scale: `|std − 0.5| < 0.3` | normalization mismatch |
| 4 | Gate-0 reconstruction: `recon_amp_range / image_amp_range >= 0.5` | catastrophic recon collapse |

For v16, Gates 2/3/4 PASS; Gate 1 fails (the Chladni distribution's
tile-aligned spatial frequencies are not orthogonal to the lowest-8 DCT
basis, giving `max=0.68, mean=0.13` on raw features). However, the
*final* channel correlation after training is `max=0.67, mean=0.13` —
matching Codex final criterion #2 (`max < 0.95`, mean dominated by
near-zero pairs). Gate 1 fail flags a *design-quality* deficiency (not
the theoretically optimal lift basis) without being a launch-blocker
when criteria #2-#5 are intended outcomes.

---

## 4. Experimental setup

* **Data**: Chladni blocky-scattering, `train_n=2048, tile=4, size=16,
  frames=1` (post-Fix-K).
* **Model**: NativeVOD with `hidden=128, channels=8, time_dim=64, T=1
  (post-K)`. Total trainable parameters: 8.4 M.
* **Optimizer**: AdamW, `lr=1e-4`, `weight_decay=1e-3`,
  cosine LR with `eta_min = lr × 0.1`.
* **Diffusion**: 200-step DDPM noise schedule, rescaled to
  zero-terminal-SNR (Fix Q). v-prediction loss. 50-step DDIM sampling
  starting from the last timestep.
* **Training duration**: 1500 epochs, minibatch 256, 8 steps/epoch
  ⇒ 12 000 optimizer steps in ≈ 8 minutes on a single H100 (login
  node, no Slurm allocation).
* **EMA-of-weights** snapshot decay 0.999, swapped in for sampling.
* **Auxiliary weak decoder** (Fix R) loss weight 0.5.
* **Fixed scaling** (Fix P) computed from a `512`-sample encode pool
  immediately before training; for v16 the empirical std was 0.587 →
  scaling = 1.704.

---

## 5. Results

### 5.1 v16 baseline metrics

| metric | value | note |
|--------|-------|------|
| Verdict | **PASS 5/5** | all checks |
| `descriptor_distance(trained_sample, train_ref)` | **0.4306** | best across all versions |
| `descriptor_distance(untrained_sample, train_ref)` | 6.9328 | gap = 6.50 |
| `descriptor_distance(gate0_recon, train_ref)` | 0.1495 | substrate intact |
| amplitude range (trained) | 1.381 | vs train = 2.000 |
| entropy (trained) | 4.606 | vs train = 4.693 |
| tile_residue (trained) | 0.884 | vs train = 0.668 |
| multi-seed `std` | 0.279 | DDIM determinism on noise alone |

### 5.2 The five-criterion Codex audit

| # | criterion | v15 | **v16** |
|---|-----------|-----|---------|
| 1 | every channel `std > 0.1` | 0.109 ✓ | **0.115 ✓** |
| 2 | channel correlation `max < 0.95, mean < 0.5` | 0.992 / 0.81 ❌ | **0.672 / 0.126 ✓** |
| 3 | sample fidelity not collapsed | 0.177 ❌ | **1.381 ✓** |
| 4 | Gate-0 reconstruction holds | ✓ | **✓** (amp 2.011) |
| 5 | verdict suite PASS | PARTIAL | **PASS 5/5** |

### 5.3 Lineage table

| version | bundle | trained_d | beats_untrained | stability_std | visual |
|---------|--------|-----------|-----------------|---------------|--------|
| sweep   | A–F                              | 1.97 | YES | 0.13 | noisy |
| v8      | + G (bf16) + H (mb) + I (ckpt) + J (pin) | 1.34 | YES | 0.22 | noise texture |
| v9      | + K (static fold)                 | 1.88 | NO  | 0.25 | noise texture |
| v10     | + L (eta) + M (wd) + N (EMA) + O (1500ep) | 0.99 | YES | 0.32 | partial blocky |
| v11     | + P (LDM-scale) + Q (v-pred+zsnr) + R (weak) | 1.74 | YES | 0.61 | sharper blocky |
| v12     | + R' (deep weak) + R'' (chvar)    | — | YES | — | regressed |
| v13     | + R''' (per-ch aux)               | — | YES | — | regressed |
| v14     | + R* (soft enc-w floor)           | — | YES | — | same as v11 |
| v15     | + S (8 hand-crafted features)     | — | YES | 0.40 | amp-collapsed |
| **v16** | **+ S' (DCT-II orthogonal lift)** | **0.43** | **YES** | **0.28** | **sharp blocky** |

### 5.4 Forensic verification

Per-timestep noise prediction MSE (v-target):

| t | v16 v-MSE | v10 ε-MSE (pre-Q) | improvement |
|---|-----------|-------------------|-------------|
| 1 | 13.3 | 36.5 | 2.7× |
| 25 | 11.1 | 30.0 | 2.7× |
| 50 | 5.3 | 19.3 | 3.6× |
| 100 | 1.6 | 2.0 | 1.2× |

Compared to pre-Fix-Q v10, v16 reduces small-timestep MSE by 2.7-3.6×.
Per-channel std and correlation (post-train, n=64 samples):

```
per-channel std:   [0.442, 0.371, 0.423, 0.332, 0.387, 0.386, 0.115, 0.171]
per-channel mean:  [-0.12, -0.12, -0.12, +0.04, -0.11, -0.31, +0.31, +0.15]
collapsed channels (std<0.1): []
channel correlation:  max=0.672, mean=0.126
```

All channels carry useful spatial-frequency information; no posterior
collapse; pairwise correlations are dominated by near-zero entries
(mean 0.126) with a single 0.67 outlier corresponding to the dominant
DC + low-frequency pair.

### 5.5 Visual samples

`baseline_v16/samples/` contains the canonical sample grids:

* `train_reference.png` — 8 random Chladni training samples
* `trained_sample.png` — 8 DDIM samples from the v16 EMA model
* `trained_multi_seed.png` — 12 samples across three random seeds
* `gate0_recon.png` — encoder→decoder round-trip on training inputs

Visual inspection: trained samples reproduce the high-contrast
4×4-tiled blocky structure of the training distribution. Different
seeds produce visually distinct tile arrangements (multi-seed std
≈ 0.28), confirming that the diffusion process samples across the
mode space rather than collapsing onto a single mode.

---

## 6. Stage 1: real-image RGB 64×64 substrate

To test whether the v16 fix bundle is Chladni-specific or transfers to a
real-image distribution, we train on **CIFAR-10 RGB upsampled to 64×64**.
It does not transfer unchanged. The substrate `U(t,y,x,c)` is preserved, but
the hand-crafted DCT lift fails Codex's preflight on RGB data and is replaced
by learned heads (§6.1–§6.2), and the diffusion training needed three fixes
(§6.3).

### 6.1 Architecture change: learned Conv2d projection head

The v16 grayscale heads (`nn.Linear(1, C)` encoder, `nn.Linear(C, 1)`
decoder, with DCT lift on the input) are replaced by:

```
RGBConvEncoder:
    Conv2d(3, width=64, k=3, p=1) → SiLU → Conv2d(64, C=8, k=1)
RGBConvDecoder:
    Conv2d(C=8, width=64, k=3, p=1) → SiLU → Conv2d(64, 3, k=1)
```

No spatial downsample (substrate stays at 64×64). The 3×3 conv lets the
encoder learn local RGB combinations, and the 1×1 conv projects to the
substrate channel count. We deliberately mirror the **first-stage** of
the Stable Diffusion VAE encoder (Rombach 2022 LDM) — `Conv2d(3, 128,
k=3, p=1)` followed by ResNet/downsample blocks — but keep VOD's
hidden=64 size and skip downsampling to isolate the projection-head
question from the spatial-compression question.

This is **not** an external pretrained encoder. The conv weights are
learned from scratch on reconstruction alone, then frozen before the diffusion
model is trained (§6.3).

### 6.2 Why we abandoned hand-crafted lift on RGB

Three preflight failures (v15 hand-crafted features, v15-orth Linear,
v15-fixed-Q + per-channel scale) showed:

* DCT raw feature self-correlation on Chladni: `max=0.68, mean=0.13`
  (acceptable for v16 grayscale).
* DCT raw feature self-correlation on CIFAR RGB: `max=0.99, mean=0.87`
  (RGB channels are naturally correlated in natural images).
* Forced orthogonalization via `nn.utils.parametrizations.orthogonal`
  caused encoder activations to collapse to zero (gradient flow
  pathology in the parametrization init).
* Fixed-orthogonal QR projection retained downstream channel
  correlation max=0.97 because the Linear projection of correlated
  features cannot manufacture independent channels.

We concluded — confirmed by Codex review (cited in Acknowledgements)
— that **hand-crafted decorrelation cannot solve a decorrelation
problem whose ground truth is data-correlated**. The learned conv
gives the encoder enough capacity to find a useful (not necessarily
orthogonal) representation.

### 6.3 What the first runs got wrong

The first Stage 1 run (May: 1,024 images, 48,000 steps) passed all five
verdict checks, with a descriptor distance of 3.89 against 9.89 untrained. The
samples were nevertheless blurry colour regions, and their amplitude range was
only 38% of the training images'. There were three separate causes:

1. **Latent scaling drift.** The scaling factor was measured on the untrained
   encoder, which then kept training on the reconstruction loss. In a replay the
   scaled latent std rose from 1 to 4.17, so the denoiser worked at the wrong
   noise levels. The heads are now trained for 3,000 steps and frozen, and the
   scaling is measured afterwards.
2. **Limited view.** An output pixel depended on at most 49 px of the 64×64
   field. The denoiser now has self-attention at its 16×16 bottleneck.
3. **Noise schedule.** A pattern that is constant over the image has 4,096
   times the signal-to-noise ratio of a single cell, so image-wide colour is
   decided at very high noise. The linear 200-level schedule jumped past that
   range on its first sampling step. Even an exact denoiser would keep only 22%
   of the colour variation with 50 sampling steps. We now use a shifted cosine
   schedule with 1,000 levels and 100 sampling steps.

With the first two fixed and 50,000 training images, the schedule alone moves
the Fréchet distance (§6.5) from 21.0 to 6.9. The five-check verdict passes in
both cases, so we no longer use it as evidence of sample quality.

### 6.4 Tuning

Each tuning run has 80,000 steps at batch size 32, a learning-rate warmup and
random left-right flips.

| Noise shift | Peak learning rate | Hidden width | Fréchet distance |
|---|---|---|---|
| 2 | 6e-4 | 128 | 8.3 |
| 3 | 6e-4 | 128 | 5.7 |
| 4 | 6e-4 | 128 | 5.4 |
| 3 | 2e-4 | 128 | 5.3 |
| 4 | 2e-4 | 128 | 5.2 |
| 3 | 2e-4 | 192 | 4.7 |
| **4** | **2e-4** | **192** | **4.5** |

The noise shift matters most. The learning rate that wins in short runs (6e-4)
is not the best one in full runs. Repeating one setting with a second seed
changed the distance by 0.1. The full table is in
[`stage1_stage2_fixes.md`](stage1_stage2_fixes.md#stage-1-tuning).

### 6.5 Results

The final model has 21.2M parameters. It trained for 81,276 steps on 50,000
images, in about 45 minutes and 15 GB on one H100.

| | Linear schedule | Shifted cosine | **Tuned** | Real test images |
|---|---|---|---|---|
| Fréchet distance | 21.0 | 6.9 | **4.7** | 0.4 |
| Per-image colour std | 0.025 | 0.105 | **0.121** | 0.139 |
| Pairwise difference | 0.009 | 0.083 | **0.099** | 0.121 |

*1,000 samples, 100 sampling steps, compared with 1,000 held-out test images.
The tuned settings were chosen on the same test images, so 4.7 is slightly
optimistic.*

![Stage 1 samples](figures/stage1_tuning.png)

*Rows 1–3: shifted cosine before tuning. Rows 4–7: tuned. Last row: real
images. Not contrast-stretched.*

Reconstruction through the frozen heads is visually identical to the input
(mean squared error 0.00014 on a [−1, 1] range). Cars, ships and some animals
are recognisable in the samples; others cannot be identified, and all are
blurrier than real images. Among 200 samples we found no copies of training
images.

### 6.6 Sharpness and higher resolution (exploratory)

These are single runs, and the Stage 1 defaults did not change. Details and
sample images: [`high_resolution_trials.md`](high_resolution_trials.md).

**Blur.** CIFAR-10 images are 32 px, enlarged to 64 px. We fine-tuned the Stage 1
model for 3,000 steps on 10,000 Tiny ImageNet images, once at their native 64 px
and once shrunk to 32 px and enlarged again. Samples reached 86% and 1.5% of the
fine detail of real images, respectively. The blur therefore comes mainly from the
training images. Objects were not recognisable in either case.

**Resolution.** We then trained on 15,130 AFHQ animal faces, starting from the
Stage 1 weights. At 128×128, samples are sharp and many animals are recognisable,
but facial features are often misplaced. At 256×256, with fewer steps and a
smaller batch, texture is sharp but almost no sample forms a face.

**Network size.** Two more UNet levels at 128×128 (48.8M instead of 21.2M
parameters) lowered the held-out loss by at most 1%, and by 0.1% at the highest
noise levels, where layout is decided. Faces improved slightly. Network size alone
does not explain the misplaced features; longer training has not been tested.

---

## 7. Stage 2: class conditioning via additive embedding

Stage 2 tests whether the conditioning interface is intact: can a class
label, injected through the standard timestep-embedding additive path,
shift the generated distribution in a measurable way?

### 7.1 Conditioner: additive class embedding

```
class_embed: nn.Embedding(num_classes + 1, time_dim)
                     ↑                ↑
                    null token     same dim as t_emb
combined_emb = sinusoidal_t_emb(t) + class_embed(c)
                     ↑                          ↑
                  AdaLN-zero pattern: addition before broadcast
```

The combined embedding is broadcast over the spatial-temporal grid and
concatenated with the denoiser feature stack — exactly the path used by
the timestep alone in v16. The `+1` null token (initialized to zero
weight) preserves the unconditional path: `cond=None` evaluates to the
null token and recovers the v16 unconditional behaviour.

Train-time **condition dropout** at p=0.1 randomly replaces the class
id with the null token, so that classifier-free guidance (Ho & Salimans
2022) can be used when sampling.

### 7.2 Configuration

Stage 2 includes the three fixes of §6.3 but **not** the tuning of §6.4: noise
shift 2, hidden width 128 (9.5M parameters), learning rate 1e-4, about 48,000
steps on 50,000 images. Its numbers should therefore not be read as a
conditional-versus-unconditional comparison with the tuned Stage 1 model.

### 7.3 Results

Guidance needs no retraining. Class accuracy is measured with a CIFAR-10
classifier that reaches 90% on real test images; chance is 10%.

| Guidance scale | Class accuracy | Fréchet distance | Per-image colour std |
|---|---|---|---|
| 1 (off) | 27% | 5.8 | 0.110 |
| 2 | 43% | 4.6 | 0.122 |
| **3 (default)** | **56%** | **4.5** | 0.136 |
| 5 | 65% | 5.9 | 0.163 |

![Stage 2 guidance](figures/stage2_guidance.png)

*Guidance 1, 3 and 5, three rows each. Columns are airplane, automobile, bird,
cat, deer, dog, frog, horse, ship and truck.*

A same-noise test confirms that the label is used: changing only the class
changes the samples by a mean squared error of 0.056 without guidance. With
guidance 3, trucks, ships and horses are recognisable, while cats, dogs, birds
and frogs are still blurry. At scale 5, colours start to look oversaturated.

The May run, before the fixes, showed only a shift in colour tone by class. We
had attributed this to scale and expected to need about 100M parameters or a
much larger dataset. The 9.5M-parameter model above shows that this estimate
was too pessimistic.

### 7.4 What Stage 2 shows

1. The additive time-embedding path also carries class information, without a
   separate architecture for conditioning.
2. Conditioning does not affect reconstruction, because the heads are frozen
   before the conditional model is trained.
3. The null token keeps the unconditional path working, which guidance relies
   on.

Text and audio conditioning are untested.

---

## 8. Discussion

### 8.1 What v16 did and did not solve

VOD's *type-B substrate-shared* hypothesis is supported in three
incremental settings:

* **v16 Chladni** (16×16 grayscale synthetic, §5): full-PASS verdict,
  sharp blocky-tile generation, descriptor distance 0.43 vs untrained
  6.93.
* **Stage 1 RGB64** (CIFAR-10 RGB upsampled to 64×64, §6): Fréchet distance
  4.7 (21.0 with the linear schedule, 0.4 for real images), with some
  recognisable objects.
* **Stage 2 class conditioning** (10 CIFAR classes, §7): 56% class accuracy
  at guidance 3.

Moving from v16 to Stage 1 required learned convolutional heads in place of
the DCT lift, bottleneck attention in the denoiser, and the training changes of
§6.3. Stage 2 adds a class embedding on the time-embedding path. The substrate
`U(t,y,x,c)` keeps the same form throughout: one shared, pixel-aligned field.

**Open scaling.** Widening the model from 9.5M to 21.2M parameters lowered the
Stage 1 distance by about 0.65, so model size is still a limit. We have not
separated the effects of still larger models, more data and longer training.

**Weak checks hide failures.** Stage 1 samples passed every automatic check
while being nearly grey, and per-image contrast stretching in the saved grids
hid it. Comparing colour variation with real images and looking at unstretched
samples shows the problem at once.

### 8.2 The Linear(1, C) encoder lesson

An encoder that takes a scalar input (single-channel image, raw audio
amplitude, etc.) and projects to an `C`-channel latent via
`Linear(1, C)` cannot, in principle, produce mutually-informative
channels. This was a structural failure of v8–v14 that took 3 GPU-hours
of training experiments to identify. The lesson — first sanity-check
that the lift basis is data-decorrelated — is now codified in our
preflight Gate 1.

### 8.3 The CPU preflight protocol generalizes

Most of the GPU compute we wasted on v8–v15 could have been
prevented by a CPU sanity check that takes ≈ 30 seconds:

* test that the encoder lift basis is approximately decorrelated on a
  representative data sample;
* test that Gate-0 (encode → decode) produces an image with full
  amplitude range;
* test that the latent normalization brings `std → 1.0`.

We recommend this protocol for any new latent-diffusion architecture.

### 8.4 Limitations

1. **Data**. Real-image results cover only CIFAR-10 upsampled to 64×64, whose
   true detail is 32×32. Chladni blocky-scattering is a designer-chosen
   stress test, not a public benchmark.
2. **Scale and evaluation**. At most 21.2M parameters. Distances use our own
   small classifier and 1,000 samples, and most settings were trained once.
3. **DCT lift is not data-adaptive**. PCA / wavelet / learned
   orthogonal bases may further reduce post-train channel correlation.
4. **Gate-1 preflight does not strictly PASS for Chladni**. The
   data's tile-aligned frequencies overlap with the lowest-8 DCT basis,
   giving `max raw feature corr = 0.68`. Future work should evaluate
   data-adaptive bases (PCA, learned orthogonal) where Gate 1 *does*
   pass.

### 8.5 Future work

1. **Self-stratified data selection (untested hypothesis)**. To scale beyond
   toy data without using all 1.28M ImageNet images, one option is to cluster
   the candidates with the model's own features and sample evenly across
   clusters, in the spirit of the anchor + dilution mix used in our companion
   APT-Transformer pretraining.

   An earlier draft presented this as a property specific to type B, because
   the encoder was said to be trained jointly with the diffusion model. We
   withdraw that claim. The encoder never received a diffusion gradient: Fix D
   detaches the latent, in v16 as well as in Stage 1/2, and Stage 1/2 now
   freeze the encoder first.

   A check on CIFAR-10 with the unconditional Stage 1 model shows which
   features could carry such a signal (10,000 training and 2,000 test images):

   | Features | kNN class accuracy | Cluster–class NMI | Rare-class share |
   |---|---|---|---|
   | Pixels, 4×4 average | 37% | 0.11 | 22% |
   | Encoder latent, 4×4 average | 39% | 0.12 | 22% |
   | Denoiser bottleneck, untrained | 30% | 0.11 | 22% |
   | Denoiser bottleneck, trained | **48%** | **0.17** | 23% |
   | Random selection | – | – | 22% |

   *kNN uses 20 neighbours (chance 10%); clustering is k-means with 100
   clusters. Rare-class share: the five rarest classes' share of 1,000 images
   picked evenly across clusters from a 10:1 long-tailed pool, mean of 10
   draws (standard deviation about 1–2 points; 50% would be balanced).
   Denoiser features use noise level t = 200 of 1000.*

   The encoder adds almost nothing over raw pixels. The denoiser does learn
   class information without labels, but selecting data with it was no better
   than random selection here. Learned denoiser features are also known from
   other diffusion models (Baranchuk et al. 2022; Xiang et al. 2023), so they
   are not an advantage of type B. Before relying on self-selection, compare
   models trained on equal-sized subsets chosen at random, by class balance,
   by an external encoder such as DINO, and by VOD's denoiser features. If
   random selection does as well, use random selection.
2. **Object-level conditioning**. With the December fixes and guidance 3, a
   classifier recognises the requested class in 56% of Stage 2 samples, but
   cats, dogs, birds and frogs are still blurry. In unconditional trials, sharper
   training images removed most of the blur and a larger network helped little
   (§6.6). The effect of longer training and more data has not been measured.
   The first steps are to apply the Stage 1 settings of §6.4 to Stage 2 and to
   train on images that are natively 64 px or larger.
3. **Text conditioning** via the existing `enc_text` projection head.
   The same additive-time-embedding path used for class id should
   accept a learned text-token aggregation; cross-attention is not
   strictly required at this scale.
4. **Multi-modal joint training** with all four projection heads
   (`image, video, audio, text`) active. The substrate is designed
   for this; tested only on image to date.
5. **Type-B vs type-A baseline comparison**. Train a small LDM on the
   same Chladni and CIFAR-RGB64 setups for a head-to-head verdict on
   per-FLOP / per-sample efficiency.

---

## 9. Conclusion

We presented VOD, a working type-B substrate-shared diffusion model,
and demonstrated three incrementally harder settings:

1. **v16 Chladni** (synthetic 16×16 grayscale, §5): full PASS-5/5,
   sharp tile generation, lineage of fifteen literature-grounded
   fixes from non-converging prototype to baseline.
2. **Stage 1 RGB64** (real CIFAR-10 RGB upsampled to 64×64, §6): learned
   convolutional heads and three training fixes give a Fréchet distance of 4.7
   and some recognisable objects, without an external VAE.
3. **Stage 2 class conditioning** (§7): an `nn.Embedding(11, time_dim)`
   on the timestep-embedding path, with classifier-free guidance, gives 56%
   class accuracy.

All three settings diffuse a single shared field `U(t,y,x,c)`. We argue this is
the minimum viable demonstration that type-B is a real architectural
choice, distinct from both LDM (type A, modality-private VAE) and
Sora-style (type C, modality-private encoder + shared backbone). The
fix bundle, preflight protocol, and three baselines (v16 / RGB64 /
RGB64-cond) are released as a single open repository.

The distinction from LDM is architectural, not a matter of training. Like
LDM, Stage 1/2 train and freeze an encoder and decoder before the diffusion
model. What differs is their role: each image head is two convolutions (7,179
parameters for encoder and decoder together, under 0.1% of the model), the field
keeps the full pixel resolution, and it is designed to be shared by all
modalities. Only images have been tested on real data, so whether sharing one
field helps across modalities is still open.

Future work moves the same substrate toward ImageNet-scale data. How to choose
that data is a separate, open question (§8.5): in a first check, selection by
the model's own features did no better than random selection.

---

## Acknowledgements

Codex review (multiple rounds) for catching the `Linear(1, C)`
structural failure, the redundant `Fix R*/R**` reinventing-cycle, and
the absence of CPU preflight. The lineage v11–v16 would not have
converged without that external sanity check.

---

## Appendix A: artifact paths

### v16 Chladni baseline (§5)

| path | content |
|------|---------|
| `baseline_v16/v16_ckpt.pt` | trained model + optimizer + scheduler state, ep=1499 |
| `baseline_v16/unconditional_fidelity_result_v16.json` | full numerical evaluation |
| `baseline_v16/unconditional_fidelity_report_v16.md` | human-readable verdict report |
| `baseline_v16/v16_diffusion_forensic.json` | three-layer forensic data |
| `baseline_v16/samples/*.png` | 8×16×16 visualization grids |
| `scripts/ablations/run_unconditional_fidelity_v16.py` | reproduction script |
| `scripts/sanity_v16_lift.py` | CPU preflight sanity gate |
| `scripts/preflight_v16.py` | CPU preflight 4-gate check |
| `scripts/forensic_v16_diffusion.py` | three-layer forensic probe |

The `baseline_rgb64_*` directories and nano5 checkpoints below hold the
superseded May runs. Commands for the current runs are in
[`stage1_stage2_fixes.md`](stage1_stage2_fixes.md#reproducing); their
checkpoints are not in the repository.

### Stage 1 RGB64 (§6)

| path | content |
|------|---------|
| `baseline_rgb64_conv/{train_reference,gate0_recon,trained_sample,trained_multi_seed,untrained_sample,random_noise_baseline,zero_baseline}.png` | sample grids |
| `baseline_rgb64_conv/rgb64_conv_result.json` | numerical evaluation |
| `baseline_rgb64_conv/rgb64_conv_report.md` | verdict + per-source metrics |
| `scripts/ablations/run_real_image_rgb64.py` | reproduction script (RGBConvEncoder/Decoder) |
| `scripts/preflight_rgb64.py` | CPU preflight 5-hard-gate (G6 ch-corr is diagnostic only) |
| nano5: `runs/rgb64_conv_ckpt/v8_latest.pt` | trained model (97 MB) |

### Stage 2 class conditioning (§7)

| path | content |
|------|---------|
| `baseline_rgb64_cond/per_class_grid.png` | 10 classes × 4 samples per-class grid |
| `baseline_rgb64_cond/cond_class0.png` | 8 samples all cls=0 (same-noise ablation) |
| `baseline_rgb64_cond/cond_random.png` | 8 samples random class, **identical noise seeds** |
| `baseline_rgb64_cond/{trained_sample,trained_multi_seed,untrained_sample,gate0_recon,random_noise_baseline,zero_baseline}.png` | unconditional sample set |
| `baseline_rgb64_cond/rgb64_cond_result.json` | metrics + `stage2_cond` block (cond_effect_mse=0.0552) |
| `baseline_rgb64_cond/rgb64_cond_report.md` | verdict + per-source metrics |
| `scripts/ablations/run_real_image_rgb64_cond.py` | reproduction script (ClassConditioner + v_loss_cond + v_ddim_sample_cond) |
| nano5: `runs/rgb64_cond_ckpt/v8_latest.pt` | trained model with conditioner (97 MB) |

## Appendix B: key references

1. Rombach R., Blattmann A., Lorenz D., Esser P., Ommer B. (2022).
   *High-Resolution Image Synthesis with Latent Diffusion Models.*
   CVPR 2022. arXiv:2112.10752. **[Fix P scaling factor]**
2. Lin S., Liu B., Li J., Yang X. (2024).
   *Common Diffusion Noise Schedules and Sample Steps are Flawed.*
   WACV 2024. arXiv:2305.08891. **[Fix Q zero-SNR + v-pred]**
3. Karras T., Aittala M., Aila T., Laine S. (2022).
   *Elucidating the Design Space of Diffusion-Based Generative Models.*
   NeurIPS 2022. **[Fix N EMA + EDM framework]**
4. He J., Spokoyny D., Neubig G., Berg-Kirkpatrick T. (2019).
   *Lagging Inference Networks and Posterior Collapse in Variational
   Autoencoders.* ICLR 2019. **[Fix R aux weak decoder]**
5. Ho J., Jain A., Abbeel P. (2020). *Denoising Diffusion Probabilistic
   Models.* NeurIPS 2020. **[base DDPM, Fix E]**
6. Ho J., Salimans T. (2022). *Classifier-Free Diffusion Guidance.*
   NeurIPS 2021 workshop / arXiv:2207.12598.
   **[Stage 2 condition dropout + null token + CFG infrastructure]**
7. Stable Diffusion VAE encoder reference notes —
   [madebyollin gist](https://gist.github.com/madebyollin/ff6aeadf27b2edbc51d05d5f97a595d9)
   and [hkproj VAE breakdown](https://deepwiki.com/hkproj/pytorch-stable-diffusion/4.3-vae-encoder-and-decoder).
   **[Stage 1 first-stage 3×3 conv pattern reference]**
8. Lindeberg T. (1994). *Scale-Space Theory in Computer Vision.*
   Kluwer / Springer. **[Fix S' DCT-II lift basis classical context]**
9. Evans T., Parthasarathy N., Merzic H., Hénaff O. J. (2024). *Data curation via
   joint example selection further accelerates multimodal learning.*
   arXiv:2406.17711. **[§8.5 data selection background]**
10. Baranchuk D., Rubachev I., Voynov A., Khrulkov V., Babenko A. (2022).
   *Label-Efficient Semantic Segmentation with Diffusion Models.*
   ICLR 2022. arXiv:2112.03126. **[§8.5 denoiser features]**
11. Xiang W., Yang H., Huang D., Wang Y. (2023). *Denoising Diffusion
   Autoencoders are Unified Self-supervised Learners.* ICCV 2023.
   arXiv:2303.09769. **[§8.5 denoiser features]**
12. Hoogeboom E., Heek J., Salimans T. (2023). *simple diffusion: End-to-end
   diffusion for high resolution images.* ICML 2023. arXiv:2301.11093.
   **[§6.3 shifted noise schedule]**
13. Nichol A., Dhariwal P. (2021). *Improved Denoising Diffusion Probabilistic
   Models.* ICML 2021. arXiv:2102.09672. **[§6.3 cosine schedule]**
