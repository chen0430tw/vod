# Sharpness and high-resolution trials

**Date**: 2026-12-28
**Status**: exploratory. Single runs from one-off scripts; the Stage 1/2 defaults
are unchanged.

Stage 1/2 samples are blurry and only 64×64. These trials ask two questions:
where does the blur come from, and does the same model work at 128×128 and
256×256?

## Summary

- **Blur came mainly from the training images.** Stage 1/2 train on 32 px
  CIFAR-10 images enlarged to 64 px, which contain almost no fine detail. After a
  short fine-tune on sharp 64 px images, samples had 86% of the fine detail of
  real images, against 1.5% with softened copies of the same images.
- **128×128 works partly.** Animal faces are sharp and many are recognisable, but
  eyes and noses are often misplaced.
- **256×256 fails.** Fur texture is sharp, but almost no sample forms a face.
- **A deeper, 2.3 times larger network helped only slightly** at 128×128: at most
  1% lower held-out loss and a few better faces. Network size alone does not
  explain the misplaced features.
- **Training length is the main untested suspect.** Each image was seen about 42
  times at 128×128. More images and the design of the original network are also
  untested.

## 1. Where the blur comes from

Two copies of the tuned Stage 1 model were fine-tuned for 3,000 steps on the same
10,000 Tiny ImageNet images (200 classes). One used the native 64 px images; the
other used them shrunk to 32 px and enlarged again, which imitates the CIFAR-10
setup. Everything else was equal.

| | Fine detail | Detail on edges | Fréchet distance |
|---|---|---|---|
| Before fine-tuning | 0.7% | 0.38 | 10.6 |
| Softened images | 1.5% | 0.48 | 2.3 |
| **Sharp images** | **86%** | **0.69** | **1.3** |
| Real sharp images | 100% | 0.68 | 0.2 |

*Fine detail: luminance power above what a 32 px image can hold, relative to
real sharp images. Detail on edges: correlation between fine detail and edges.
Fréchet distance is measured against real sharp images with the small CIFAR-10
classifier of [`stage1_stage2_fixes.md`](stage1_stage2_fixes.md#how-to-read-the-numbers).
It is not comparable with the Stage 1/2 scores, which use other reference images.*

![Softened and sharp training images](figures/sharpness_trial.png)

*Generated samples. Top two rows: trained on softened images. Bottom two rows:
trained on sharp images, from the same starting noise.*

The encoder/decoder heads have to be retrained too. The CIFAR-10 heads kept only
49% of the fine detail of real sharp images; after fine-tuning they kept all of it.

Sharper is not the same as recognisable: objects cannot be identified in either
set after so short a run.

## 2. 128×128 and 256×256

**Data**: AFHQ animal faces (cats, dogs, wild animals), 15,130 training images
and 1,000 held out. **Start**: tuned Stage 1 weights, with the heads fine-tuned
for 2,000 steps and then frozen. **Common settings**: peak learning rate 2e-4,
cosine decay, random flips. The noise shift was doubled with each doubling of
resolution; it was not tuned.

| | 128×128 | 128×128, deeper | 256×256 |
|---|---|---|---|
| Parameters | 21.2M | 48.8M | 21.2M |
| Steps × batch size | 20,000 × 32 | 20,000 × 32 | 16,000 × 16 |
| Times each image was seen | 42 | 42 | 17 |
| Noise shift | 8 | 8 | 16 |
| Per-image colour std (real 0.107) | 0.103 | 0.103 | 0.089 |
| Animal recognisable | many | many | almost none |
| Facial features | often misplaced | slightly better | mostly absent |

The last two rows are judgements from looking at unselected samples, not
measurements. 256×256 also had fewer steps and a smaller batch, so this
comparison does not isolate the effect of resolution.

For each model, the eight samples closest to the training set were inspected;
none was a copy.

### Deeper network

The original UNet shrinks a 128 px image to 32×32 at its lowest level. The deeper
version adds levels at 16×16 and 8×8, each with self-attention. Data, steps,
starting weights and seeds were the same.

| Noise level (of 1,000) | Change in held-out loss |
|---|---|
| 0–199 (least noise) | −0.3% |
| 200–399 | −0.8% |
| 400–599 | −1.0% |
| 600–799 | −0.8% |
| 800–999 (most noise) | −0.1% |

*Same 1,000 held-out images and the same noise for both models. All but the last
row are well above the image-to-image variation. Each model was trained once, so
run-to-run variation is unknown.*

![128×128, original and deeper network](figures/afhq128_depth.png)

*The first 16 pairs, unselected, in pairs of rows: original network above, deeper network
below, from the same starting noise.*

We expected the largest gain at the highest noise levels, where overall layout is
decided. It did not appear there, so a too-shallow network is probably at most a
small part of the problem. The deeper network is also larger, so this run cannot
separate depth from size.

### Two failed attempts

Both concern the added levels; the original network trained without trouble.

1. **No normalisation.** Added levels built like the existing blocks (two
   convolutions with SiLU) let the signal grow until the last block output exactly
   zero and stopped learning. Loss and samples matched the original network, which
   looked like "depth does not help". Check that a new branch has a non-zero output
   before reading such a result.
2. **NaN after step 7,000.** With normalisation and residual blocks, training broke
   between steps 7,000 and 7,500. The exact source was not recorded.

The successful run also started those residual blocks at zero, used full precision
in the added levels, and had a guard that skips non-finite steps. The guard never
triggered. Which of the other two changes, if either, prevented the NaN is not
known.

## Next step

Train the deeper 128×128 model longer, changing nothing else. If faces become
regular, training length was the limit. If they do not, look at the original
network, which has no normalisation in its convolution blocks, and at the noise
shift. Return to 256×256 only after 128×128 works.

## Reproducing

The scripts and checkpoints are not in the repository. The deeper network is not
part of `vod_minimal`, so its checkpoint cannot be loaded with the library alone.
On one H100, 20,000 steps at 128×128 took about 47 minutes for the deeper network.

Check the terms of the AFHQ and Tiny ImageNet datasets before publishing a model
trained on them.
