#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Unit tests for OFDM Demodulator"""

import numpy as np
import pytest
import torch

from sionna.phy.mapping import QAMSource
from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator


class TestOFDMDemodulator:
    """Tests for the OFDMDemodulator class"""

    def test_cyclic_prefixes(self, device, precision):
        """Test demodulation with various cyclic prefix lengths"""
        batch_size = 64
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [0, 1, 12, 36, fft_size]:
            modulator = OFDMModulator(
                cp_length, precision=precision, device=device
            )
            demodulator = OFDMDemodulator(
                fft_size, 0, cp_length, precision=precision, device=device
            )
            x = qam_source([batch_size, num_ofdm_symbols, fft_size])
            x_time = modulator(x)
            x_hat = demodulator(x_time)

            assert torch.max(torch.abs(x - x_hat)) < 1e-5

    def test_higher_dimensions(self, device, precision):
        """Test demodulator with higher dimensional inputs"""
        batch_size = [64, 12, 6]
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [1, 12, 36]:
            modulator = OFDMModulator(
                cp_length, precision=precision, device=device
            )
            demodulator = OFDMDemodulator(
                fft_size, 0, cp_length, precision=precision, device=device
            )
            x = qam_source(batch_size + [num_ofdm_symbols, fft_size])
            x_time = modulator(x)
            x_hat = demodulator(x_time)

            assert torch.max(torch.abs(x - x_hat)) < 1e-5

    def test_overlapping_input(self, device, precision):
        """Test demodulator handles extra trailing samples"""
        batch_size = 64
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [0, 12]:
            modulator = OFDMModulator(
                cp_length, precision=precision, device=device
            )
            demodulator = OFDMDemodulator(
                fft_size, 0, cp_length, precision=precision, device=device
            )
            x = qam_source([batch_size, num_ofdm_symbols, fft_size])
            x_time = modulator(x)

            # Add extra trailing samples
            x_time = torch.cat([x_time, x_time[..., :10]], dim=-1)
            x_hat = demodulator(x_time)

            assert torch.max(torch.abs(x - x_hat)) < 1e-5

    def test_variable_cyclic_prefixes(self, device, precision):
        """Test demodulation with variable cyclic prefix lengths per symbol"""
        batch_size = 32
        fft_size = 72
        num_ofdm_symbols = fft_size
        qam_source = QAMSource(4, precision=precision, device=device)

        cp_lengths = np.arange(fft_size)
        modulator = OFDMModulator(
            cp_lengths, precision=precision, device=device
        )
        demodulator = OFDMDemodulator(
            fft_size, 0, cp_lengths, precision=precision, device=device
        )

        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)
        x_hat = demodulator(x_time)

        assert torch.max(torch.abs(x - x_hat)) < 1e-5

    def test_l_min_phase_compensation(self, device, precision):
        """Test that l_min phase compensation works correctly"""
        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16
        qam_source = QAMSource(4, precision=precision, device=device)

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )

        # Test with l_min = 0
        demodulator_0 = OFDMDemodulator(
            fft_size, 0, cp_length, precision=precision, device=device
        )
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)
        x_hat_0 = demodulator_0(x_time)

        assert torch.max(torch.abs(x - x_hat_0)) < 1e-5

    def test_output_shape(self, device, precision):
        """Test that output has correct shape"""
        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16
        qam_source = QAMSource(4, precision=precision, device=device)

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        demodulator = OFDMDemodulator(
            fft_size, 0, cp_length, precision=precision, device=device
        )

        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)
        x_hat = demodulator(x_time)

        assert x_hat.shape == x.shape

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

        wave_a = OFDMModulator(cp_a, precision=precision, device=device)(x)
        wave_b = OFDMModulator(cp_b, precision=precision, device=device)(x)
        wave_c = OFDMModulator(cp_c, precision=precision, device=device)(x)
        wave_d = OFDMModulator(cp_d, precision=precision, device=device)(
            x[:, :14, :]
        )
        wave_s8 = OFDMModulator(8, precision=precision, device=device)(x)
        wave_s12 = OFDMModulator(12, precision=precision, device=device)(x)

        # Initial build with schedule A
        demodulator = OFDMDemodulator(
            fft_size, 0, cp_a, precision=precision, device=device
        )
        y_a = demodulator(wave_a)
        assert demodulator.built
        assert torch.equal(
            y_a,
            OFDMDemodulator(
                fft_size, 0, cp_a, precision=precision, device=device
            )(wave_a),
        )

        # Array A -> Array B (same total length, shifted long CP)
        demodulator.cyclic_prefix_length = cp_b
        assert not demodulator.built
        assert demodulator._ind is None
        y_b = demodulator(wave_b)
        expected_b = OFDMDemodulator(
            fft_size, 0, cp_b, precision=precision, device=device
        )(wave_b)
        assert torch.equal(y_b, expected_b)
        assert torch.max(torch.abs(x - y_b)) < 1e-5

        # Array B -> Array C (different total CP length)
        demodulator.cyclic_prefix_length = cp_c
        assert not demodulator.built
        y_c = demodulator(wave_c)
        assert torch.equal(
            y_c,
            OFDMDemodulator(
                fft_size, 0, cp_c, precision=precision, device=device
            )(wave_c),
        )

        # Array C -> Array D (different symbol count)
        demodulator.cyclic_prefix_length = cp_d
        assert not demodulator.built
        y_d = demodulator(wave_d)
        assert torch.equal(
            y_d,
            OFDMDemodulator(
                fft_size, 0, cp_d, precision=precision, device=device
            )(wave_d),
        )

        # Array -> Scalar clears cached index buffer
        demodulator.cyclic_prefix_length = 8
        assert not demodulator.built
        assert demodulator._ind is None
        y_s8 = demodulator(wave_s8)
        assert demodulator._ind is None
        assert torch.equal(
            y_s8,
            OFDMDemodulator(
                fft_size, 0, 8, precision=precision, device=device
            )(wave_s8),
        )

        # Scalar -> Array rebuilds index buffer
        demodulator.cyclic_prefix_length = cp_b
        assert not demodulator.built
        y_sa = demodulator(wave_b)
        assert torch.equal(y_sa, expected_b)

        # Scalar -> Scalar
        demodulator.cyclic_prefix_length = 12
        y_s12 = demodulator(wave_s12)
        assert torch.equal(
            y_s12,
            OFDMDemodulator(
                fft_size, 0, 12, precision=precision, device=device
            )(wave_s12),
        )

        # Invalid negative assignment must not corrupt valid built state
        with pytest.raises(ValueError):
            demodulator.cyclic_prefix_length = -1
        assert demodulator.built
        assert torch.equal(demodulator(wave_s12), y_s12)

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    @pytest.mark.parametrize("change", ["l_min", "same_fft"])
    def test_reconfigure_before_backward(self, device, precision, change, compiled):
        """Reconfiguration must not overwrite phase values saved for backward."""

        def receiver(l_min):
            return OFDMDemodulator(64, l_min, 8, precision=precision, device=device)

        dtype = torch.complex64 if precision == "single" else torch.complex128
        x = torch.randn(144, dtype=dtype, device=device, requires_grad=True)
        rx = receiver(0)
        if compiled:
            torch._dynamo.reset()
            forward = torch.compile(rx, fullgraph=True)
        else:
            forward = rx
        first = forward(x)
        if change == "l_min":
            rx.l_min = -4
        else:
            rx.fft_size = 64
        second = forward(x)
        weights = torch.randn_like(first)
        loss = ((first + second) * weights).real.sum()
        loss.backward()

        ref = x.detach().clone().requires_grad_()
        target = receiver(0)(ref) + receiver(-4 if change == "l_min" else 0)(ref)
        (target * weights).real.sum().backward()
        torch.testing.assert_close(x.grad, ref.grad)

    @pytest.mark.parametrize("block", [OFDMModulator, OFDMDemodulator])
    def test_cp_is_a_snapshot(self, device, block):
        """External writes must not change the CP behind cached gather indices."""
        cp = torch.tensor([4, 2], dtype=torch.int32, device=device)
        args = () if block is OFDMModulator else (64, 0)
        layer = block(*args, cyclic_prefix_length=cp, device=device)
        shape = (2, 64) if block is OFDMModulator else (134,)
        x = torch.randn(shape, dtype=torch.complex64, device=device)
        before = layer(x)
        cp.copy_(cp.flip(0))
        original = cp.flip(0)
        torch.testing.assert_close(layer.cyclic_prefix_length, original)
        layer.cyclic_prefix_length.zero_()
        torch.testing.assert_close(layer.cyclic_prefix_length, original)
        torch.testing.assert_close(layer(x), before)
        layer.cyclic_prefix_length = cp
        fresh = block(*args, cyclic_prefix_length=cp, device=device)
        torch.testing.assert_close(layer(x), fresh(x))

    def test_dynamic_l_min_and_fft_size_update(self, device, precision):
        """Test updating l_min and fft_size refreshes phase compensation and indices."""
        batch_size = 4
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        x_64 = qam_source([batch_size, num_ofdm_symbols, 64])
        x_128 = qam_source([batch_size, num_ofdm_symbols, 128])
        wave_64 = OFDMModulator(16, precision=precision, device=device)(x_64)
        wave_128 = OFDMModulator(16, precision=precision, device=device)(x_128)

        # A new phase must remain registered without mutating the old phase.
        demod = OFDMDemodulator(
            64, 0, 16, precision=precision, device=device
        )
        _ = demod(wave_64)
        phase_buf_before = demod._phase_compensation
        demod.l_min = -4
        assert demod._phase_compensation is not phase_buf_before
        assert demod.get_buffer("_phase_compensation") is demod._phase_compensation
        torch.testing.assert_close(phase_buf_before, torch.ones_like(phase_buf_before))
        y_lmin = demod(wave_64)
        expected_lmin = OFDMDemodulator(
            64, -4, 16, precision=precision, device=device
        )(wave_64)
        assert torch.equal(y_lmin, expected_lmin)

        # Invalid l_min must not corrupt state
        with pytest.raises(ValueError):
            demod.l_min = 1
        assert demod.l_min == -4
        assert torch.equal(demod(wave_64), expected_lmin)

        # fft_size update with scalar CP refreshes phase compensation
        demod.fft_size = 128
        assert not demod.built
        y_128 = demod(wave_128)
        expected_128 = OFDMDemodulator(
            128, -4, 16, precision=precision, device=device
        )(wave_128)
        assert torch.equal(y_128, expected_128)

        # Invalid fft_size must not corrupt state
        with pytest.raises(ValueError):
            demod.fft_size = 0
        assert demod.fft_size == 128
        assert torch.equal(demod(wave_128), expected_128)

        # fft_size update with variable (1D) CP refreshes both phase and indices
        cp_var = np.full(num_ofdm_symbols, 16)
        cp_var[0] = 20
        wave_64_var = OFDMModulator(
            cp_var, precision=precision, device=device
        )(x_64)
        wave_128_var = OFDMModulator(
            cp_var, precision=precision, device=device
        )(x_128)
        demod_var = OFDMDemodulator(
            64, -2, cp_var, precision=precision, device=device
        )
        _ = demod_var(wave_64_var)
        demod_var.fft_size = 128
        assert not demod_var.built
        assert demod_var._ind is None
        y_128_var = demod_var(wave_128_var)
        expected_128_var = OFDMDemodulator(
            128, -2, cp_var, precision=precision, device=device
        )(wave_128_var)
        assert torch.equal(y_128_var, expected_128_var)


class TestOFDMDemodulatorCompile:
    """Tests for torch.compile compatibility"""

    def test_trailing_samples_compile_without_graph_breaks(
        self, device, precision
    ):
        """Test trailing-sample removal compiles as a single graph."""
        fft_size = 64
        cp_length = 16
        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        demodulator = OFDMDemodulator(
            fft_size, 0, cp_length, precision=precision, device=device
        )
        compiled_demodulator = torch.compile(demodulator, fullgraph=True)

        qam_source = QAMSource(4, precision=precision, device=device)
        x = qam_source([4, 14, fft_size])
        x_time = modulator(x)
        x_time = torch.cat([x_time, torch.zeros_like(x_time[..., :1])], dim=-1)

        x_hat = compiled_demodulator(x_time)
        torch.testing.assert_close(x_hat, x)

    def test_demodulator_compile(self, device, precision, mode):
        """Test that OFDMDemodulator works with torch.compile"""
        if device == "cpu" and mode != "default":
            pytest.skip("Only default mode supported on CPU")

        batch_size = 32
        fft_size = 64
        num_ofdm_symbols = 14
        cp_length = 16

        modulator = OFDMModulator(
            cp_length, precision=precision, device=device
        )
        demodulator = OFDMDemodulator(
            fft_size, 0, cp_length, precision=precision, device=device
        )
        compiled_demodulator = torch.compile(demodulator, mode=mode)

        qam_source = QAMSource(4, precision=precision, device=device)
        x = qam_source([batch_size, num_ofdm_symbols, fft_size])
        x_time = modulator(x)

        # Run compiled version
        x_hat_compiled = compiled_demodulator(x_time)

        # Run non-compiled version for comparison
        demodulator2 = OFDMDemodulator(
            fft_size, 0, cp_length, precision=precision, device=device
        )
        x_hat = demodulator2(x_time)

        assert torch.allclose(x_hat, x_hat_compiled, atol=1e-5)

    def test_dynamic_reconfiguration_compile(self, device, precision):
        """Updating l_min and cyclic_prefix_length works under torch.compile."""
        fft_size = 64
        num_ofdm_symbols = 14
        x = QAMSource(4, precision=precision, device=device)(
            [4, num_ofdm_symbols, fft_size]
        )
        wave_16 = OFDMModulator(16, precision=precision, device=device)(x)
        wave_8 = OFDMModulator(8, precision=precision, device=device)(x)

        # Scalar CP + l_min + scalar CP update stays fullgraph-compatible
        torch._dynamo.reset()
        demod = OFDMDemodulator(
            fft_size, 0, 16, precision=precision, device=device
        )
        compiled = torch.compile(demod, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(wave_16), x)

        demod.l_min = -3
        torch.testing.assert_close(
            compiled(wave_16),
            OFDMDemodulator(
                fft_size, -3, 16, precision=precision, device=device
            )(wave_16),
        )

        demod.cyclic_prefix_length = 8
        torch.testing.assert_close(
            compiled(wave_8),
            OFDMDemodulator(
                fft_size, -3, 8, precision=precision, device=device
            )(wave_8),
        )

        # Variable CP schedule A -> B rebuilds gather indices under compile
        torch._dynamo.reset()
        cp_a = np.full(num_ofdm_symbols, 8)
        cp_a[0] = 12
        cp_b = np.full(num_ofdm_symbols, 8)
        cp_b[7] = 12
        wave_a = OFDMModulator(cp_a, precision=precision, device=device)(x)
        wave_b = OFDMModulator(cp_b, precision=precision, device=device)(x)

        demod_var = OFDMDemodulator(
            fft_size, 0, cp_a, precision=precision, device=device
        )
        compiled_var = torch.compile(demod_var, backend="eager")
        assert torch.equal(
            compiled_var(wave_a),
            OFDMDemodulator(
                fft_size, 0, cp_a, precision=precision, device=device
            )(wave_a),
        )
        demod_var.cyclic_prefix_length = cp_b
        assert torch.equal(
            compiled_var(wave_b),
            OFDMDemodulator(
                fft_size, 0, cp_b, precision=precision, device=device
            )(wave_b),
        )


class TestOFDMModDemod:
    """End-to-end tests for modulator and demodulator"""

    def test_end_to_end(self, device, precision):
        """E2E test verifying that all shapes can be properly inferred"""
        fft_size = 72
        num_ofdm_symbols = 14
        qam_source = QAMSource(4, precision=precision, device=device)

        for cp_length in [0, 1, 5, 12]:
            for padding in [0, 1, 5, 71]:
                modulator = OFDMModulator(
                    cp_length, precision=precision, device=device
                )
                demodulator = OFDMDemodulator(
                    fft_size, 0, cp_length, precision=precision, device=device
                )

                x_rg = qam_source([128, 1, 1, num_ofdm_symbols, fft_size])
                x_time = modulator(x_rg)

                # Add padding
                if padding > 0:
                    pad = torch.zeros_like(x_time)[..., :padding]
                    x_time = torch.cat([x_time, pad], dim=-1)

                x_f = demodulator(x_time)
                assert x_f.shape == torch.Size(
                    [128, 1, 1, num_ofdm_symbols, fft_size]
                )

    def test_end_to_end_variable_cp(self, device, precision):
        """E2E test with variable cyclic prefix lengths"""
        fft_size = 72
        num_ofdm_symbols = 72
        qam_source = QAMSource(4, precision=precision, device=device)

        cp_lengths = np.arange(fft_size)
        for padding in [0, 1, 5]:
            modulator = OFDMModulator(
                cp_lengths, precision=precision, device=device
            )
            demodulator = OFDMDemodulator(
                fft_size, 0, cp_lengths, precision=precision, device=device
            )

            x_rg = qam_source([32, 1, 1, num_ofdm_symbols, fft_size])
            x_time = modulator(x_rg)

            if padding > 0:
                pad = torch.zeros_like(x_time)[..., :padding]
                x_time = torch.cat([x_time, pad], dim=-1)

            x_f = demodulator(x_time)
            assert x_f.shape == torch.Size(
                [32, 1, 1, num_ofdm_symbols, fft_size]
            )

    def test_dynamic_cp_reconfiguration_end_to_end(self, device, precision):
        """Reused TX/RX must match freshly constructed endpoints after CP switch."""
        fft_size = 512
        num_ofdm_symbols = 28
        qam_source = QAMSource(2, precision=precision, device=device)
        x = qam_source([2, num_ofdm_symbols, fft_size])

        cp_a = np.full(num_ofdm_symbols, 36)
        cp_a[0] = 52
        cp_b = np.full(num_ofdm_symbols, 36)
        cp_b[14] = 52

        tx_reused = OFDMModulator(cp_a, precision=precision, device=device)
        rx_reused = OFDMDemodulator(
            fft_size, 0, cp_a, precision=precision, device=device
        )

        # Initial run on schedule A
        x_hat_a = rx_reused(tx_reused(x))
        assert torch.max(torch.abs(x - x_hat_a)) < 1e-5

        # Switch both endpoints to schedule B
        tx_reused.cyclic_prefix_length = cp_b
        rx_reused.cyclic_prefix_length = cp_b

        tx_fresh_b = OFDMModulator(cp_b, precision=precision, device=device)
        rx_fresh_b = OFDMDemodulator(
            fft_size, 0, cp_b, precision=precision, device=device
        )

        wave_fresh_b = tx_fresh_b(x)
        wave_reused_b = tx_reused(x)
        assert torch.equal(wave_reused_b, wave_fresh_b)

        # All four TX/RX combinations must match and recover the grid
        x_fresh_fresh = rx_fresh_b(wave_fresh_b)
        x_reused_fresh = rx_fresh_b(wave_reused_b)
        x_fresh_reused = rx_reused(wave_fresh_b)
        x_reused_reused = rx_reused(wave_reused_b)

        assert torch.equal(x_reused_fresh, x_fresh_fresh)
        assert torch.equal(x_fresh_reused, x_fresh_fresh)
        assert torch.equal(x_reused_reused, x_fresh_fresh)
        assert torch.max(torch.abs(x - x_fresh_fresh)) < 1e-5
