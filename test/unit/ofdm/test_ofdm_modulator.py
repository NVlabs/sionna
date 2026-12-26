#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Unit tests for OFDM Modulator"""

import numpy as np
import pytest
import torch

from sionna.phy.mapping import QAMSource
from sionna.phy.ofdm import OFDMModulator


class TestOFDMModulator:
    """Tests for the OFDMModulator class"""

    def test_cyclic_prefixes(self, device, precision):
        """Test that cyclic prefix is correctly implemented"""
        batch_size = 64
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [1, 12, 36, fft_size]:
            modulator = OFDMModulator(
                cp_length, precision=precision, device=device
            )
            x = qam_source([batch_size, num_ofdm_symbols, fft_size])
            x_time = modulator(x)
            x_time = x_time.reshape(batch_size, num_ofdm_symbols, -1)

            # Check that CP equals the end of the symbol
            assert torch.allclose(
                x_time[..., :cp_length],
                x_time[..., -cp_length:],
                atol=1e-5
            )

    def test_cyclic_prefix_too_large(self, device, precision):
        """Test that CP larger than FFT size raises error"""
        fft_size = 72
        cp_length = fft_size + 1
        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        qam_source = QAMSource(4, precision=precision, device=device)
        x = qam_source([64, 14, fft_size])

        with pytest.raises(ValueError):
            modulator(x)

    def test_variable_cyclic_prefixes(self, device, precision):
        """Test per-OFDM symbol cyclic prefix length"""
        batch_size = 64
        fft_size = 72
        num_ofdm_symbols = fft_size
        qam_source = QAMSource(4, precision=precision, device=device)

        cp_lengths = np.arange(fft_size)
        modulator = OFDMModulator(
            cp_lengths, precision=precision, device=device
        )
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)

        # Verify CP for each symbol
        start = 0
        for i in range(num_ofdm_symbols):
            end = start + cp_lengths[i] + fft_size
            x_sym = x_time[..., start:end]
            if cp_lengths[i] > 0:
                assert torch.allclose(
                    x_sym[..., :cp_lengths[i]],
                    x_sym[..., -cp_lengths[i]:],
                    atol=1e-5
                )
            start = end

    def test_higher_dimensions(self, device, precision):
        """Test modulator with higher dimensional inputs"""
        batch_size = [64, 12, 6]
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [1, 12, 36]:
            modulator = OFDMModulator(
                cp_length, precision=precision, device=device
            )
            x = qam_source(batch_size + [num_ofdm_symbols, fft_size])
            x_time = modulator(x)
            x_time = x_time.reshape(*batch_size, num_ofdm_symbols, -1)

            assert torch.allclose(
                x_time[..., :cp_length],
                x_time[..., -cp_length:],
                atol=1e-5
            )

    def test_variable_cyclic_prefixes_higher_dimensions(self, device, precision):
        """Test per-OFDM symbol CP length with multi-dimensional batch size"""
        batch_size = [64, 12, 6]
        fft_size = 72
        num_ofdm_symbols = fft_size
        qam_source = QAMSource(4, precision=precision, device=device)

        cp_lengths = np.arange(fft_size)
        modulator = OFDMModulator(
            cp_lengths, precision=precision, device=device
        )
        x = qam_source(batch_size + [num_ofdm_symbols, fft_size])
        x_time = modulator(x)

        start = 0
        for i in range(num_ofdm_symbols):
            end = start + cp_lengths[i] + fft_size
            x_sym = x_time[..., start:end]
            if cp_lengths[i] > 0:
                assert torch.allclose(
                    x_sym[..., :cp_lengths[i]],
                    x_sym[..., -cp_lengths[i]:],
                    atol=1e-5
                )
            start = end

    def test_output_length(self, device, precision):
        """Test that output has correct length"""
        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16
        qam_source = QAMSource(4, precision=precision, device=device)

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)

        expected_length = num_ofdm_symbols * (fft_size + cp_length)
        assert x_time.shape[-1] == expected_length

    def test_zero_cyclic_prefix(self, device, precision):
        """Test modulator with zero cyclic prefix"""
        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        modulator = OFDMModulator(0, precision=precision, device=device)
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)

        expected_length = num_ofdm_symbols * fft_size
        assert x_time.shape[-1] == expected_length

    def test_dynamic_cyclic_prefix_update(self, device, precision):
        """Test updating cyclic_prefix_length after first call invalidates cache."""
        batch_size = 4
        fft_size = 64
        num_ofdm_symbols = 28
        qam_source = QAMSource(4, precision=precision, device=device)
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])

        cp_a = np.full(num_ofdm_symbols, 8)
        cp_a[0] = 12
        cp_b = np.full(num_ofdm_symbols, 8)
        cp_b[14] = 12
        cp_c = np.full(num_ofdm_symbols, 10)
        cp_d = np.full(14, 8)
        cp_d[0] = 12

        # Initial build with schedule A
        modulator = OFDMModulator(cp_a, precision=precision, device=device)
        y_a = modulator(x)
        assert modulator.built
        assert torch.equal(
            y_a, OFDMModulator(cp_a, precision=precision, device=device)(x)
        )

        # Array A -> Array B (same total length, shifted long CP)
        modulator.cyclic_prefix_length = cp_b
        assert not modulator.built
        assert modulator._ind is None
        y_b = modulator(x)
        expected_b = OFDMModulator(cp_b, precision=precision, device=device)(x)
        assert torch.equal(y_b, expected_b)
        assert not torch.equal(y_b, y_a)

        # Array B -> Array C (different total CP length)
        modulator.cyclic_prefix_length = cp_c
        assert not modulator.built
        y_c = modulator(x)
        assert torch.equal(
            y_c, OFDMModulator(cp_c, precision=precision, device=device)(x)
        )

        # Array C -> Array D (different symbol count)
        modulator.cyclic_prefix_length = cp_d
        with pytest.raises(ValueError):
            modulator(x)
        assert not modulator.built
        x_14 = x[:, :14, :]
        y_d = modulator(x_14)
        assert torch.equal(
            y_d, OFDMModulator(cp_d, precision=precision, device=device)(x_14)
        )

        # Array -> Scalar clears cached index buffer
        modulator.cyclic_prefix_length = 8
        assert not modulator.built
        assert modulator._ind is None
        y_scalar = modulator(x)
        assert modulator._ind is None
        assert torch.equal(
            y_scalar, OFDMModulator(8, precision=precision, device=device)(x)
        )

        # Scalar -> Array rebuilds index buffer
        modulator.cyclic_prefix_length = cp_b
        assert not modulator.built
        y_sa = modulator(x)
        assert torch.equal(y_sa, expected_b)

        # Scalar -> Scalar (valid) and invalid scalar (> fft_size) re-validation
        modulator.cyclic_prefix_length = 12
        y_s12 = modulator(x)
        assert torch.equal(
            y_s12, OFDMModulator(12, precision=precision, device=device)(x)
        )

        # Invalid negative assignment must not corrupt valid built state
        with pytest.raises(ValueError):
            modulator.cyclic_prefix_length = -1
        assert modulator.built
        assert torch.equal(modulator(x), y_s12)

        # Scalar larger than fft_size must be rejected on next build
        modulator.cyclic_prefix_length = fft_size + 1
        assert not modulator.built
        with pytest.raises(ValueError):
            modulator(x)
        assert not modulator.built


class TestOFDMModulatorCompile:
    """Tests for torch.compile compatibility"""

    def test_modulator_compile(self, device, precision, mode):
        """Test that OFDMModulator works with torch.compile"""
        if device == "cpu" and mode != "default":
            pytest.skip("Only default mode supported on CPU")

        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        compiled_modulator = torch.compile(modulator, mode=mode)

        qam_source = QAMSource(4, precision=precision, device=device)
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])

        # Run compiled version
        x_time_compiled = compiled_modulator(x)

        # Run non-compiled version for comparison
        modulator2 = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        x_time = modulator2(x)

        assert torch.allclose(x_time, x_time_compiled, atol=1e-5)

    def test_first_call_compiles_as_fullgraph(self, device, precision):
        """Lazy-build CP validation must not split the first compiled call."""
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16
        x = QAMSource(4, precision=precision, device=device)(
            [4, num_ofdm_symbols, fft_size]
        )

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        # Earlier compiled calls in this class share the recompile budget of
        # `Block.__call__`, and exceeding it is a hard error with fullgraph.
        torch._dynamo.reset()
        compiled_modulator = torch.compile(modulator, fullgraph=True)
        actual = compiled_modulator(x)

        expected = OFDMModulator(
            cp_length, precision=precision, device=device
        )(x)
        torch.testing.assert_close(actual, expected)

    def test_dynamic_cyclic_prefix_compile(self, device, precision):
        """Updating cyclic_prefix_length works under torch.compile."""
        fft_size = 64
        num_ofdm_symbols = 14
        x = QAMSource(4, precision=precision, device=device)(
            [4, num_ofdm_symbols, fft_size]
        )

        # Scalar -> scalar remains fullgraph-compatible
        torch._dynamo.reset()
        mod_scalar = OFDMModulator(16, precision=precision, device=device)
        compiled_scalar = torch.compile(
            mod_scalar, backend="eager", fullgraph=True
        )
        y1 = compiled_scalar(x)
        torch.testing.assert_close(
            y1, OFDMModulator(16, precision=precision, device=device)(x)
        )
        mod_scalar.cyclic_prefix_length = 8
        y2 = compiled_scalar(x)
        torch.testing.assert_close(
            y2, OFDMModulator(8, precision=precision, device=device)(x)
        )

        # Variable CP schedule A -> B rebuilds gather indices under compile
        torch._dynamo.reset()
        cp_a = np.full(num_ofdm_symbols, 8)
        cp_a[0] = 12
        cp_b = np.full(num_ofdm_symbols, 8)
        cp_b[7] = 12
        mod_var = OFDMModulator(cp_a, precision=precision, device=device)
        compiled_var = torch.compile(mod_var, backend="eager")
        ya = compiled_var(x)
        assert torch.equal(
            ya, OFDMModulator(cp_a, precision=precision, device=device)(x)
        )
        mod_var.cyclic_prefix_length = cp_b
        yb = compiled_var(x)
        assert torch.equal(
            yb, OFDMModulator(cp_b, precision=precision, device=device)(x)
        )
