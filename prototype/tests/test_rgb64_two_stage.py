"""Two-stage training in the Stage 1 and Stage 2 scripts: heads and scaling stay fixed.

Runs the script in a subprocess because importing it patches LATENT_T and
LATENT_HW globally, which would leak into the other tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ablations"
_HEADS = ("enc_image.", "enc_video.", "dec_image.", "dec_video.")

# Stands in for the Hugging Face package so no CIFAR-10 download is needed.
_FAKE_DATASETS = """
import numpy as np
from PIL import Image
def load_dataset(*args, **kwargs):
    rng = np.random.default_rng(0)
    return [{"img": Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)),
             "label": i % 10} for i in range(8)]
"""


def _run(cwd: Path, script: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_SCRIPTS / script), "--cpu", "--image-size", "16", "--train-n", "8",
         "--minibatch-size", "4", "--hidden", "4", "--channels", "4",
         "--time-dim", "8", "--n-samples", "2", "--lr", "1e-3",
         "--checkpoint-dir", "ckpt", "--checkpoint-every", "1",
         "--out", "out", "--report-out", "r.json", "--md-out", "r.md", *extra],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(cwd), "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2"}, timeout=300,
    )


def _load(cwd: Path, tag: str) -> dict:
    return torch.load(cwd / "ckpt" / f"v8_{tag}.pt", map_location="cpu")


@pytest.fixture(scope="module", params=["run_real_image_rgb64.py", "run_real_image_rgb64_cond.py"],
                ids=["stage1", "stage2"])
def trained(request, tmp_path_factory):
    cwd = tmp_path_factory.mktemp("rgb64")
    (cwd / "datasets.py").write_text(_FAKE_DATASETS, encoding="utf-8")
    result = _run(cwd, request.param, "--ae-steps", "20", "--epochs", "2")
    assert result.returncode == 0, result.stderr
    return cwd, request.param, result.stdout


def _assert_same_heads_different_denoiser(a: dict, b: dict) -> None:
    heads = [k for k in a["model"] if k.startswith(_HEADS)]
    others = [k for k in a["model"] if not k.startswith(_HEADS)]
    assert heads and all(torch.equal(a["model"][k], b["model"][k]) for k in heads)
    assert any(not torch.equal(a["model"][k], b["model"][k]) for k in others)
    assert a["scaling"] == pytest.approx(b["scaling"], rel=1e-5)


def test_heads_and_scaling_are_fixed_while_the_denoiser_trains(trained):
    cwd, _, stdout = trained
    assert "scaled latent std=1.0000" in stdout
    _assert_same_heads_different_denoiser(_load(cwd, "ep1"), _load(cwd, "ep2"))
    ema = _load(cwd, "ep2")["ema"]
    assert not any(k.startswith(_HEADS) for k in ema)
    assert any(k.startswith("denoiser.attn.") for k in ema)


def test_resume_keeps_heads_and_scaling(trained):
    cwd, script, _ = trained
    result = _run(cwd, script, "--ae-steps", "20", "--epochs", "3", "--resume", "ckpt/v8_ep2.pt")
    assert result.returncode == 0, result.stderr
    assert "resumed from" in result.stdout and "[ae] step=" not in result.stdout
    _assert_same_heads_different_denoiser(_load(cwd, "ep2"), _load(cwd, "ep3"))


def test_weak_decoder_is_rejected_in_two_stage_mode(trained):
    cwd, script, _ = trained
    result = _run(cwd, script, "--ae-steps", "20", "--epochs", "1", "--w-weak", "0.5")
    assert result.returncode != 0 and "--ae-steps 0" in result.stderr
