"""Two-stage training in the Stage 1 and Stage 2 scripts: heads and scaling stay fixed.

Runs the script in a subprocess because importing it patches LATENT_T and
LATENT_HW globally, which would leak into the other tests.
"""

from __future__ import annotations

import math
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


def test_resume_rejects_a_different_noise_schedule(trained):
    cwd, script, stdout = trained
    assert "noise schedule: shifted_cosine  steps=1000  α_bar[-1]=0.000000" in stdout
    result = _run(cwd, script, "--ae-steps", "20", "--epochs", "3", "--resume", "ckpt/v8_ep2.pt",
                  "--noise-schedule", "linear")
    assert result.returncode != 0 and "different noise schedule" in result.stderr


_GUIDANCE_CHECK = """
import sys, types
sys.path.insert(0, sys.argv[1])
import torch
import run_real_image_rgb64_cond as R
calls = []
class Fake:
    # v depends on the class, so guidance has a known effect; 0 stands for "no class".
    def denoise(self, x, *, t, cond=None):
        calls.append(cond is None)
        c = torch.zeros(len(x)) if cond is None else cond.float()
        return c.view(-1, 1).expand_as(x)
s = R.make_shifted_cosine_schedule(50, 2.0)
def sample(cond, w):
    calls.clear()
    x = R.v_ddim_sample_cond(Fake(), (2, 4), s, num_steps=5, device="cpu", dtype=torch.float32,
                             generator=torch.Generator().manual_seed(0), cond=cond, guidance=w)
    return x, list(calls)
one = torch.tensor([1, 2])
plain, n1 = sample(one, 1.0)
guided, n3 = sample(one, 3.0)
tripled, _ = sample(3 * one, 1.0)
assert n1 == [False] * 5 and n3 == [False, True] * 5
assert torch.allclose(guided, tripled, atol=1e-5) and not torch.allclose(guided, plain)
a, n = sample(None, 3.0)
assert n == [True] * 5
"""


def test_guidance_extrapolates_from_the_unconditional_prediction(tmp_path):
    (tmp_path / "datasets.py").write_text(_FAKE_DATASETS, encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", _GUIDANCE_CHECK, str(_SCRIPTS)],
                            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONUTF8": "1",
                                 "OMP_NUM_THREADS": "2"}, timeout=120)
    assert result.returncode == 0, result.stderr


def test_stage1_learning_rate_follows_warmup_and_cosine_across_resume(tmp_path):
    (tmp_path / "datasets.py").write_text(_FAKE_DATASETS, encoding="utf-8")
    script = "run_real_image_rgb64.py"
    common = ("--ae-steps", "5", "--warmup-steps", "3", "--cosine-eta-floor", "0.1")

    def expected(step, total):
        cos = 0.5 * (1 + math.cos(math.pi * step / total))
        return 1e-3 * min(1.0, (step + 1) / 3) * (0.1 + 0.9 * cos)

    def next_lr(tag):
        return _load(tmp_path, tag)["opt"]["param_groups"][0]["lr"]

    result = _run(tmp_path, script, *common, "--epochs", "4")       # 2 steps per epoch
    assert result.returncode == 0, result.stderr
    assert next_lr("ep1") == pytest.approx(expected(2, 8))
    assert next_lr("ep4") == pytest.approx(expected(8, 8))
    # An older checkpoint holds the state of another scheduler class.
    path = tmp_path / "ckpt" / "v8_ep2.pt"
    ck = torch.load(path, map_location="cpu")
    ck["lr_scheduler"] = {"last_epoch": 4, "base_lrs": [1e-3], "T_max": 8}
    torch.save(ck, path)
    result = _run(tmp_path, script, *common, "--epochs", "4", "--resume", "ckpt/v8_ep2.pt")
    assert result.returncode == 0, result.stderr
    assert next_lr("ep3") == pytest.approx(expected(6, 8))


_FLIP_CHECK = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
import run_real_image_rgb64 as R
seen, data = [], {}
real_loss, real_build = R.v_loss, R.build_batched_targets
def loss(m, x0, schedule):
    seen.append((m, x0.detach().clone()))
    return real_loss(m, x0, schedule)
def build(*a, **k):
    out = real_build(*a, **k)
    data.update(out[0])
    return out
R.v_loss, R.build_batched_targets = loss, build
sys.argv = ["x", *sys.argv[2:]]
R.main()
m = seen[0][0]
with torch.no_grad():
    plain = R.batched_encode(m, data).float()
    mirror = R.batched_encode(m, {k: v.flip(-2) for k, v in data.items()}).float()
scale = 1 / plain.std()
counts = [0, 0]
for _, x0 in seen:
    for x in x0:
        d = [float((ref * scale - x).abs().flatten(1).amax(1).min()) for ref in (plain, mirror)]
        assert min(d) < 1e-3, d
        counts[d[1] < d[0]] += 1
print("counts", *counts)
"""


@pytest.mark.parametrize("flag, mirrored", [("--hflip", True), ("--no-hflip", False)])
def test_stage1_hflip_trains_on_latents_of_mirrored_images(tmp_path, flag, mirrored):
    (tmp_path / "datasets.py").write_text(_FAKE_DATASETS, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _FLIP_CHECK, str(_SCRIPTS), "--cpu", "--image-size", "16",
         "--train-n", "8", "--minibatch-size", "4", "--hidden", "4", "--channels", "4",
         "--time-dim", "8", "--n-samples", "2", "--ae-steps", "5", "--epochs", "5", flag,
         "--out", "out", "--report-out", "r.json", "--md-out", "r.md"],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONUTF8": "1",
             "OMP_NUM_THREADS": "2"}, timeout=300)
    assert result.returncode == 0, result.stderr
    plain, mirror = map(int, result.stdout.split("counts")[-1].split())
    assert plain + mirror == 40 and plain > 0
    assert (mirror > 0) == mirrored
