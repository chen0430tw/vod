"""Per-experiment metrics stub for VOD/LDM comparison.

Per `HVBD_VOD_Claude_Work_Guide.md` §9 acceptance criteria:

Static HVBD verdict — whether trained_sample is closer to ref than
no-anchor baseline; whether multi-domain diversity is achieved;
whether mosaic/grid artifact appeared (failure mode).

VOD vs LDM verdict — training time, params/storage, multi-domain
coverage, cross-domain composition, out-of-anchor recall, per-domain
quality, whether domain routing is required.

Smoke metrics (cheap, no FID/CLIPScore — guide §7 explicitly says no
heavy FID dependency in first round).

Usage:
    py -3.13 scripts/eval_samples.py \
        --generated-dir experiments/static_anchor_ablation/vod_100m_hvbd/generated \
        --train-ref-dir data/hvbd_static/cells/anchor_core_v1 \
        --report-out experiments/static_anchor_ablation/vod_100m_hvbd/eval.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_image_set(d: Path, max_n: int = 64) -> np.ndarray:
    paths = sorted(d.glob("*.png"))[:max_n]
    if not paths:
        return np.zeros((0, 0, 0, 3), dtype=np.float32)
    imgs = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((64, 64), Image.BILINEAR)
        imgs.append(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)
    return np.stack(imgs, axis=0)


def descriptor(arr: np.ndarray) -> dict:
    """6-dim aggregate: mean, std, finite_ratio, amp_range, entropy, unique_color_count."""
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "finite_ratio": 0.0,
                "amp_range": 0.0, "entropy": 0.0, "unique_colors": 0}
    finite = float(np.isfinite(arr).all(axis=(1, 2, 3)).mean())
    flat = arr.reshape(arr.shape[0], -1)
    mean = float(arr.mean())
    std = float(arr.std())
    amp_range = float(flat.max(axis=1).mean() - flat.min(axis=1).mean())
    # crude entropy via 32-bin histogram per image then mean
    ents = []
    for i in range(arr.shape[0]):
        h, _ = np.histogram(arr[i].ravel(), bins=32)
        p = h / max(1, h.sum())
        p = p[p > 0]
        ents.append(float(-(p * np.log2(p)).sum()))
    return {
        "mean": mean,
        "std": std,
        "finite_ratio": finite,
        "amp_range": amp_range,
        "entropy": float(np.mean(ents)),
        "unique_colors": int(np.unique((arr * 127 + 128).clip(0, 255).astype(np.uint8).reshape(-1, 3),
                                        axis=0).shape[0]),
    }


def diversity_pixel_std(arr: np.ndarray) -> float:
    if arr.shape[0] < 2:
        return 0.0
    n = arr.shape[0]
    diffs = []
    for i in range(min(n, 16)):
        for j in range(i + 1, min(n, 16)):
            diffs.append(float(np.mean((arr[i] - arr[j]) ** 2)))
    return float(np.mean(diffs)) if diffs else 0.0


# Grid-detector constants. Amplitudes are for images in [-1, 1].
GRID_MIN_PERIOD = 6.0      # px; shorter repeats are texture, not a cell layout
GRID_PERIOD_STEP = 0.25    # px; cell pitch is rarely an integer after resizing
GRID_EDGE_FLOOR = 0.05     # ignore steps smaller than ~6 grey levels
GRID_EDGE_CONTRAST = 1.5   # edge must exceed this multiple of its local mean
# Raw per-image evidence is ramped to 0..1 over this range. Calibrated on
# HVBD_anchor_core_v1 at 64x64: single cells have p95 = 0.32, multi-cell
# crops (2.5-8 cells wide) have p5 = 0.32-0.37.
GRID_RAW_CLEAN = 0.30
GRID_RAW_GRID = 0.40


def _line_coverage(arr: np.ndarray) -> np.ndarray:
    """(N, H, W, C) -> (N, W-1): for each vertical pixel boundary, the
    fraction of rows with a locally salient edge there (within +-1 px)."""
    edge = np.abs(np.diff(arr, axis=2)).mean(axis=-1)
    pad = np.pad(edge, ((0, 0), (0, 0), (3, 3)), mode="reflect")
    local_mean = np.lib.stride_tricks.sliding_window_view(pad, 7, axis=2).mean(axis=-1)
    salient = (edge > GRID_EDGE_FLOOR) & (edge > GRID_EDGE_CONTRAST * local_mean)
    pad = np.pad(salient, ((0, 0), (0, 0), (1, 1)))
    near = pad[:, :, :-2] | pad[:, :, 1:-1] | pad[:, :, 2:]
    return near.mean(axis=1)


def _periodic_line_score(coverage: np.ndarray) -> np.ndarray:
    """Best evenly spaced set of full-span lines, per image, in [0, 1].

    A candidate layout scores as its weakest line minus the typical
    coverage between lines, so every line must be present and dense
    texture (edges everywhere) cancels out."""
    n_img, n = coverage.shape
    best = np.zeros(n_img)
    for period in np.arange(GRID_MIN_PERIOD, n / 2 + GRID_PERIOD_STEP, GRID_PERIOD_STEP):
        for phase in range(int(np.ceil(period))):
            lines = np.rint(np.arange(phase, n - 0.5, period)).astype(int)
            if len(lines) < 2:
                continue
            between = np.ones(n, dtype=bool)
            for d in (-1, 0, 1):
                between[np.clip(lines + d, 0, n - 1)] = False
            score = (coverage[:, lines].min(axis=1)
                     - coverage[:, between].mean(axis=1))
            best = np.maximum(best, score)
    return best


def grid_artifact_score(arr: np.ndarray) -> float:
    """Detect mosaic/grid layout leakage in (N, H, W, C) images in [-1, 1].

    Returns a score in [0, 1], roughly the fraction of images that look
    like a grid, so 0.5 means about half the samples are affected.
    An image scores high only if BOTH axes contain at least two evenly
    spaced edges spanning the image (drawn lines or hard cell borders).
    Flat, smooth, noisy and one-directional striped images score low.

    Limits: a single dividing line per axis (e.g. a centred 2x2 collage)
    is not detected, and legitimate checkerboard/plaid content does count
    as a grid, so compare against the reference set's score."""
    if arr.size == 0 or min(arr.shape[1:3]) < 2 * GRID_MIN_PERIOD:
        return 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    vertical = _periodic_line_score(_line_coverage(arr))
    horizontal = _periodic_line_score(_line_coverage(arr.swapaxes(1, 2)))
    raw = np.sqrt(vertical * horizontal)
    per_image = (raw - GRID_RAW_CLEAN) / (GRID_RAW_GRID - GRID_RAW_CLEAN)
    return float(np.clip(per_image, 0.0, 1.0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generated-dir", required=True)
    p.add_argument("--train-ref-dir", required=True)
    p.add_argument("--report-out", required=True)
    p.add_argument("--max-n", type=int, default=64)
    args = p.parse_args()

    gen = load_image_set(Path(args.generated_dir), args.max_n)
    ref = load_image_set(Path(args.train_ref_dir), args.max_n)

    gen_d = descriptor(gen)
    ref_d = descriptor(ref)

    gen_diversity = diversity_pixel_std(gen)
    ref_diversity = diversity_pixel_std(ref)

    grid_score = grid_artifact_score(gen)

    # crude descriptor distance (Euclidean over 6 dims)
    keys = ["mean", "std", "finite_ratio", "amp_range", "entropy"]
    desc_dist = float(np.linalg.norm(
        np.array([gen_d[k] for k in keys]) -
        np.array([ref_d[k] for k in keys])
    ))

    payload = {
        "generated_dir": args.generated_dir,
        "train_ref_dir": args.train_ref_dir,
        "n_generated": int(gen.shape[0]),
        "n_ref": int(ref.shape[0]),
        "descriptor_generated": gen_d,
        "descriptor_ref": ref_d,
        "descriptor_distance_to_ref": desc_dist,
        "diversity_generated": gen_diversity,
        "diversity_ref": ref_diversity,
        "grid_artifact_score": grid_score,
        "warnings": [],
    }
    if grid_score > 0.5:
        payload["warnings"].append(
            f"high grid_artifact_score={grid_score:.3f} — substrate may "
            f"have learned 14×16 grid layout from anchor; reduce "
            f"anchor_prob / increase random crop / rotate / scale aug."
        )
    if gen_diversity < 0.05:
        payload["warnings"].append(
            f"low diversity={gen_diversity:.3f} — possible mode collapse"
        )

    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
