"""Tests for the grid-artifact score in scripts/eval_samples.py.

The thresholds 0.3 (acceptable) and 0.5 (diagnose) come from
docs/B200_runbook.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_samples.py"
_spec = importlib.util.spec_from_file_location("eval_samples", _SCRIPT)
eval_samples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_samples)
score = eval_samples.grid_artifact_score

ACCEPTABLE = 0.3
DIAGNOSE = 0.5
N, S = 8, 64


def _flat(value: float = 0.0) -> np.ndarray:
    return np.full((N, S, S, 3), value, dtype=np.float32)


def _noise(scale: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, (N, S, S, 3)).astype(np.float32)


def _smooth(seed: int = 0) -> np.ndarray:
    """Blurry colour blobs, like an under-trained sample."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (N, 4, 4, 3), dtype=np.uint8)
    return np.stack([
        np.asarray(Image.fromarray(x).resize((S, S), Image.BICUBIC), dtype=np.float32)
        / 127.5 - 1.0 for x in small
    ])


def _lines(base: np.ndarray, pitch: float, phase: int = 3,
           value: float = 1.0, axes=("x", "y")) -> np.ndarray:
    out = base.copy()
    at = np.rint(np.arange(phase, S, pitch)).astype(int)
    at = at[at < S]
    if "x" in axes:
        out[:, :, at] = value
    if "y" in axes:
        out[:, at] = value
    return out


def _mosaic(cell: int, seed: int = 0) -> np.ndarray:
    """Borderless tiles of random flat colour."""
    rng = np.random.default_rng(seed)
    k = S // cell + 1
    tiles = rng.uniform(-1, 1, (N, k, k, 3)).astype(np.float32)
    return tiles.repeat(cell, axis=1).repeat(cell, axis=2)[:, :S, :S]


@pytest.mark.parametrize("images", [
    pytest.param(_flat(), id="flat-grey"),
    pytest.param(_flat(1.0), id="flat-white"),
    pytest.param(_noise(), id="noise"),
    pytest.param(_smooth(), id="smooth-blobs"),
    pytest.param(np.broadcast_to(
        np.linspace(-1, 1, S, dtype=np.float32)[None, None, :, None],
        (N, S, S, 3)), id="gradient"),
    pytest.param(_lines(_flat(-1.0), 8, axes=("x",)), id="vertical-stripes"),
    pytest.param(_lines(_flat(-1.0), 8, axes=("y",)), id="horizontal-stripes"),
])
def test_non_grids_are_acceptable(images):
    assert score(images) < ACCEPTABLE


@pytest.mark.parametrize("pitch", [8, 10.5, 16, 21.3])
@pytest.mark.parametrize("value", [-1.0, 1.0])
def test_grid_lines_over_content_trigger_diagnosis(pitch, value):
    assert score(_lines(_smooth(), pitch, value=value)) > DIAGNOSE


@pytest.mark.parametrize("cell", [8, 13, 16, 20])
def test_borderless_mosaic_triggers_diagnosis(cell):
    assert score(_mosaic(cell)) > DIAGNOSE


def test_faint_grid_with_noise_triggers_diagnosis():
    images = _lines(_flat(), 12, value=0.3) + _noise(0.03)
    assert score(images) > DIAGNOSE


def test_score_tracks_fraction_of_affected_images():
    mixed = np.concatenate([_lines(_flat(-1.0), 8)[:2], _smooth()[:6]])
    assert score(mixed) == pytest.approx(0.25, abs=0.05)


def test_images_beyond_the_first_eight_are_counted():
    images = np.concatenate([_flat(), _lines(_flat(-1.0), 8)])
    assert score(images) == pytest.approx(0.5, abs=0.05)


def test_score_is_symmetric_under_transpose():
    images = _lines(_smooth(), 10.5)
    assert score(images) == pytest.approx(score(images.swapaxes(1, 2)))


@pytest.mark.parametrize("images", [
    np.zeros((0, 0, 0, 3), dtype=np.float32),
    np.zeros((2, 8, 8, 3), dtype=np.float32),
    np.full((2, S, S, 3), np.nan, dtype=np.float32),
])
def test_degenerate_input_scores_zero(images):
    assert score(images) == 0.0


@pytest.mark.parametrize("images, warns", [
    pytest.param(_lines(_smooth(), 16), True, id="grid"),
    pytest.param(_smooth(), False, id="clean"),
])
def test_cli_report_warns_only_for_grids(tmp_path, monkeypatch, images, warns):
    for name, batch in (("gen", images), ("ref", _smooth(seed=1))):
        (tmp_path / name).mkdir()
        for i, x in enumerate(batch):
            pixels = ((x + 1) * 127.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(tmp_path / name / f"{i}.png")
    out = tmp_path / "eval.json"
    monkeypatch.setattr(sys, "argv", [
        "eval_samples.py", "--generated-dir", str(tmp_path / "gen"),
        "--train-ref-dir", str(tmp_path / "ref"), "--report-out", str(out),
    ])
    eval_samples.main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert any("grid_artifact_score" in w for w in report["warnings"]) is warns
