#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Numerical and autograd coverage for LMMSE diagonal normalization."""

import pytest
import torch
from sionna.phy.mimo import lmmse_equalizer, lmmse_matrix
from sionna.phy.mimo.utils import whiten_channel


def _dtype(precision):
    return torch.complex64 if precision == "single" else torch.complex128


def _random_complex(shape, generator, dtype, device):
    """Generate identical inputs on CPU before moving to the requested device."""
    return torch.randn(shape, generator=generator, dtype=dtype).to(device)


def _covariance(factor):
    identity = torch.eye(
        factor.shape[-2], dtype=factor.dtype, device=factor.device
    )
    return factor @ factor.mH + 0.5 * identity


def _solve_reference(y, h, s):
    """Independent solve, without Sionna's whitening or Cholesky helpers."""
    g = torch.linalg.solve(h @ h.mH + s, h).mH
    diagonal = torch.diagonal(g @ h, dim1=-2, dim2=-1)
    symbols = (g @ y.unsqueeze(-1)).squeeze(-1) / diagonal
    return symbols, (1.0 / diagonal - 1.0).real


def _dense_reference(y, h, s, precision, whiten_interference=False):
    """Original diagonal calculation with the same native-precision solver."""
    if whiten_interference:
        y, h = whiten_channel(y, h, s, return_s=False)
        g = lmmse_matrix(h, s=None, precision=precision)
    else:
        g = lmmse_matrix(h, s, precision=precision)
    diagonal = torch.diagonal(g @ h, dim1=-2, dim2=-1)
    return (g @ y.unsqueeze(-1)).squeeze(-1) / diagonal, (
        1.0 / diagonal - 1.0
    ).real


def _assert_outputs(actual, expected, precision):
    rtol, atol = (1e-4, 1e-5) if precision == "single" else (1e-10, 1e-11)
    for got, want in zip(actual, expected):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(
            got, want.to(dtype=got.dtype, device=got.device), rtol=rtol, atol=atol
        )


def _weighted_loss(outputs, symbol_weights, noise_weights):
    symbols, noise = outputs
    return (symbols * symbol_weights.conj()).real.mean() + (
        0.1 * (noise * noise_weights).mean()
    )


@pytest.mark.parametrize("whiten_interference", [True, False])
def test_lmmse_outputs_and_gradients(device, precision, whiten_interference):
    """Both returned quantities and complex input gradients match a solve."""
    dtype = _dtype(precision)
    generator = torch.Generator(device="cpu").manual_seed(841)
    values = (
        _random_complex((2, 4), generator, dtype, device),
        0.5 * _random_complex((2, 4, 4), generator, dtype, device),
        0.2 * _random_complex((2, 4, 4), generator, dtype, device),
    )
    actual_inputs = tuple(v.detach().clone().requires_grad_() for v in values)
    reference_inputs = tuple(v.detach().clone().requires_grad_() for v in values)
    y, h, factor = actual_inputs
    actual = lmmse_equalizer(
        y, h, _covariance(factor),
        whiten_interference=whiten_interference, precision=precision,
    )
    y_ref, h_ref, factor_ref = reference_inputs
    expected = _solve_reference(y_ref, h_ref, _covariance(factor_ref))
    _assert_outputs(actual, expected, precision)

    # Nonuniform complex weights exercise real and imaginary symbol derivatives.
    # Factoring S keeps covariance perturbations inside the Hermitian-SPD domain.
    symbol_weights = _random_complex((2, 4), generator, dtype, device)
    noise_weights = torch.linspace(
        0.2, 1.3, 8, dtype=actual[1].dtype, device=device
    ).reshape(2, 4)
    actual_gradients = torch.autograd.grad(
        _weighted_loss(actual, symbol_weights, noise_weights), actual_inputs
    )
    reference_gradients = torch.autograd.grad(
        _weighted_loss(expected, symbol_weights, noise_weights), reference_inputs
    )
    rtol, atol = (3e-4, 3e-5) if precision == "single" else (1e-8, 1e-10)
    for got, want in zip(actual_gradients, reference_gradients):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


@pytest.mark.parametrize("whiten_interference", [True, False])
def test_lmmse_complex_gradcheck(whiten_interference):
    """Finite differences check a small double-precision CPU receiver."""
    generator = torch.Generator(device="cpu").manual_seed(347)
    inputs = (
        _random_complex((2,), generator, torch.complex128, "cpu"),
        _random_complex((2, 2), generator, torch.complex128, "cpu"),
        0.2 * _random_complex((2, 2), generator, torch.complex128, "cpu"),
    )
    inputs = tuple(v.requires_grad_() for v in inputs)

    def evaluate(y, h, factor):
        return lmmse_equalizer(
            y, h, _covariance(factor),
            whiten_interference=whiten_interference, precision="double",
        )

    # Directly perturbing an arbitrary covariance entry would violate the
    # Cholesky path's Hermitian-SPD precondition. The factor is unconstrained.
    assert torch.autograd.gradcheck(
        evaluate, inputs, eps=1e-6, atol=1e-5, rtol=1e-3
    )


@pytest.mark.parametrize("whiten_interference", [True, False])
@pytest.mark.parametrize("gradient_input", [0, 1, 2])
def test_lmmse_preserves_native_gradients(
    device, precision, whiten_interference, gradient_input
):
    """Each differentiable input retains the original contraction's rounding."""
    generator = torch.Generator(device="cpu").manual_seed(238)
    dtype = _dtype(precision)
    values = tuple(
        _random_complex(shape, generator, dtype, device)
        for shape in ((2, 4), (2, 4, 3), (2, 4, 4))
    )
    symbol_weights = _random_complex((2, 3), generator, dtype, device)
    noise_weights = torch.linspace(0.2, 1.3, 6, device=device).reshape(2, 3)
    outputs_and_gradients = []
    for function in (lmmse_equalizer, _dense_reference):
        inputs = tuple(
            value.detach().clone().requires_grad_(index == gradient_input)
            for index, value in enumerate(values)
        )
        y, h, factor = inputs
        outputs = function(
            y, h, _covariance(factor), precision=precision,
            whiten_interference=whiten_interference,
        )
        gradient, = torch.autograd.grad(
            _weighted_loss(outputs, symbol_weights, noise_weights),
            inputs[gradient_input],
        )
        outputs_and_gradients.append((*outputs, gradient))
    for actual, expected in zip(*outputs_and_gradients):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _layout_inputs(layout, dtype, device):
    generator = torch.Generator(device="cpu").manual_seed(997)

    def random(shape):
        return _random_complex(shape, generator, dtype, device)

    if layout == "unbatched":
        y, h = random((3,)), random((3, 2))
        s = _covariance(0.2 * random((3, 3)))
    elif layout in ("tall", "wide"):
        m, k = (4, 2) if layout == "tall" else (2, 4)
        y, h = random((2, m)), random((2, m, k))
        s = _covariance(0.2 * random((2, m, m)))
    elif layout == "broadcast":
        y, h = random((2, 3, 4)), random((2, 1, 4, 3))
        s = _covariance(0.2 * random((1, 3, 4, 4)))
    elif layout == "noncontiguous":
        y = random((2, 8))[..., ::2]
        h = random((2, 8, 6))[..., ::2, ::2]
        s = _covariance(0.2 * random((2, 4, 4)))
        assert not y.is_contiguous()
        assert not h.is_contiguous()
    elif layout == "expanded":
        y = random((3, 4))
        h = random((1, 4, 3)).expand(3, -1, -1)
        s = _covariance(0.2 * random((1, 4, 4))).expand(3, -1, -1)
        assert h.stride(0) == 0
        assert s.stride(0) == 0
    else:
        raise ValueError(layout)
    return y, h, s


@pytest.mark.parametrize("whiten_interference", [True, False])
@pytest.mark.parametrize(
    "layout", ["unbatched", "tall", "wide", "broadcast", "noncontiguous", "expanded"]
)
def test_lmmse_layouts(device, precision, whiten_interference, layout):
    """Diagonal reduction preserves dimensions, broadcasting, and view inputs."""
    inputs = _layout_inputs(layout, _dtype(precision), device)
    # The reference evaluates the actual rounded inputs at higher precision.
    reference_inputs = tuple(v.detach().cpu().to(torch.complex128) for v in inputs)
    expected = _solve_reference(*reference_inputs)
    actual = lmmse_equalizer(
        *inputs, whiten_interference=whiten_interference, precision=precision
    )
    _assert_outputs(actual, expected, precision)


@pytest.mark.parametrize("whiten_interference", [True, False])
@pytest.mark.parametrize("condition", ["low_snr", "high_snr", "ill_conditioned"])
def test_lmmse_regularized_channels(device, precision, whiten_interference, condition):
    """Exercise bounded channel/noise extremes while keeping the solve valid."""
    generator = torch.Generator(device="cpu").manual_seed(209)
    left, _ = torch.linalg.qr(
        torch.randn(4, 4, dtype=torch.complex128, generator=generator)
    )
    right, _ = torch.linalg.qr(
        torch.randn(4, 4, dtype=torch.complex128, generator=generator)
    )
    if condition == "ill_conditioned":
        singular_values = torch.tensor([1.0, 0.1, 0.01, 0.001], dtype=torch.float64)
        noise = 1e-3
    else:
        singular_values = torch.tensor([1.0, 0.8, 0.6, 0.4], dtype=torch.float64)
        noise = 10.0 if condition == "low_snr" else 1e-3
    h = (left * singular_values.unsqueeze(0)) @ right.mH
    y = torch.randn(4, dtype=torch.complex128, generator=generator)
    s = noise * torch.eye(4, dtype=torch.complex128)
    inputs = tuple(v.to(device=device, dtype=_dtype(precision)) for v in (y, h, s))
    expected = _solve_reference(
        *(v.detach().cpu().to(torch.complex128) for v in inputs)
    )
    if condition == "ill_conditioned" and precision == "single" and not whiten_interference:
        # The existing FP32 Cholesky path already exceeds the independent
        # double-reference tolerance here. Isolate the changed contraction
        # without relaxing tolerances; retain the independent check in double.
        expected = _dense_reference(*inputs, precision=precision)
    actual = lmmse_equalizer(
        *inputs, whiten_interference=whiten_interference, precision=precision
    )
    # These cases deliberately avoid a singular covariance or a zero stream.
    # Absolute tolerance matters for small effective noise at high SNR.
    _assert_outputs(actual, expected, precision)
