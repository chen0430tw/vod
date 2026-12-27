"""The noise schedule must leave room to decide image-wide colour while sampling."""

from __future__ import annotations

import pytest
import torch

from vod_minimal.diffusion import make_schedule, make_shifted_cosine_schedule


def _kept_std(alphas_cumprod: torch.Tensor, variance: float, sample_steps: int) -> float:
    """Std kept by DDIM with the exact denoiser on N(0, variance) data (1 = perfect)."""
    a = alphas_cumprod.double()
    ts = torch.linspace(len(a) - 1, 0, sample_steps).long().tolist()
    gain = 1.0
    for i, t in enumerate(ts):
        alpha, sigma = a[t].sqrt(), (1 - a[t]).sqrt()
        x_0 = alpha * variance / (a[t] * variance + 1 - a[t])
        eps = (1 - alpha * x_0) / sigma
        a_next = a[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), dtype=a.dtype)
        gain *= float(a_next.sqrt() * x_0 + (1 - a_next).sqrt() * eps)
    return gain / variance ** 0.5


# Per-image latent mean has std ~0.54; averaged over 64x64 cells the noise is
# 64x smaller, so its variance relative to the noise is 0.54**2 * 4096.
_IMAGE_MEAN = 0.54 ** 2 * 64 * 64


def test_old_linear_schedule_loses_image_wide_colour():
    a = make_schedule(200).alphas_cumprod
    a = (a - a[-1]) / (a[0] - a[-1]) * a[0]
    assert _kept_std(a, _IMAGE_MEAN, 50) < 0.3


@pytest.mark.parametrize("variance", [_IMAGE_MEAN, 100.0, 10.0, 1.0])
def test_shifted_cosine_keeps_every_scale(variance):
    a = make_shifted_cosine_schedule(1000, 2.0).alphas_cumprod
    assert _kept_std(a, variance, 100) > 0.85


def test_shifted_cosine_is_a_valid_schedule():
    s = make_shifted_cosine_schedule(1000, 2.0)
    a = s.alphas_cumprod
    assert len(a) == s.num_steps == 1000
    assert a[-1] == 0 and a[0] > 0.999
    assert (a[1:] < a[:-1]).all()
    assert torch.allclose(torch.cumprod(s.alphas.double(), 0).float(), a, atol=1e-5)
    assert torch.allclose(s.betas, 1 - s.alphas, atol=1e-6)


def test_shift_scales_the_noise_to_signal_ratio():
    a, b = (make_shifted_cosine_schedule(100, s).alphas_cumprod[:-1].double() for s in (1.0, 3.0))
    assert torch.allclose(((1 - b) / b).sqrt(), 3 * ((1 - a) / a).sqrt(), rtol=1e-3)


@pytest.mark.parametrize("args", [(1, 2.0), (100, 0.0), (100, -1.0)])
def test_shifted_cosine_rejects_bad_arguments(args):
    with pytest.raises(ValueError):
        make_shifted_cosine_schedule(*args)
