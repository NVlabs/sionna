#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for signal utility functions: convolve, fft, ifft, empirical_psd, empirical_aclr"""

import numpy as np
import pytest
import torch

from sionna.phy import dtypes
from sionna.phy.channel import subcarrier_frequencies
from sionna.phy.signal import convolve, fft, ifft, empirical_psd, empirical_aclr


class TestConvolve:
    """Tests for the convolve function"""

    @pytest.mark.parametrize("inp_complex", [False, True])
    @pytest.mark.parametrize("ker_complex", [False, True])
    @pytest.mark.parametrize("padding", ["valid", "same", "full"])
    def test_dtype(self, precision, device, inp_complex, ker_complex, padding):
        """Test the output dtype for all possible combinations of input dtypes"""
        rdtype = dtypes[precision]["torch"]["dtype"]
        cdtype = dtypes[precision]["torch"]["cdtype"]

        if inp_complex:
            inp = torch.randn(64, 100, dtype=cdtype, device=device)
        else:
            inp = torch.randn(64, 100, dtype=rdtype, device=device)

        if ker_complex:
            ker = torch.randn(10, dtype=cdtype, device=device)
        else:
            ker = torch.randn(10, dtype=rdtype, device=device)

        if inp_complex or ker_complex:
            out_dtype = cdtype
        else:
            out_dtype = rdtype

        out = convolve(inp, ker, padding=padding, precision=precision)
        assert out.dtype == out_dtype

    def test_shape(self, device):
        """Test the output shape for all padding modes and for even and odd kernel lengths"""
        # Even kernel length
        input_shape = [64, 16, 24, 100]
        kernel_length = 8
        inp = torch.randn(input_shape, device=device)
        ker = torch.randn(kernel_length, device=device)

        # 'valid' padding
        out = convolve(inp, ker, "valid")
        out_shape = input_shape[:-1] + [input_shape[-1] - kernel_length + 1]
        assert list(out.shape) == out_shape

        # 'same' padding
        out = convolve(inp, ker, "same")
        out_shape = input_shape
        assert list(out.shape) == out_shape

        # 'full' padding
        out = convolve(inp, ker, "full")
        out_shape = input_shape[:-1] + [input_shape[-1] + kernel_length - 1]
        assert list(out.shape) == out_shape

        # Odd kernel length
        kernel_length = 5
        ker = torch.randn(kernel_length, device=device)

        # 'valid' padding
        out = convolve(inp, ker, "valid")
        out_shape = input_shape[:-1] + [input_shape[-1] - kernel_length + 1]
        assert list(out.shape) == out_shape

        # 'same' padding
        out = convolve(inp, ker, "same")
        out_shape = input_shape
        assert list(out.shape) == out_shape

        # 'full' padding
        out = convolve(inp, ker, "full")
        out_shape = input_shape[:-1] + [input_shape[-1] + kernel_length - 1]
        assert list(out.shape) == out_shape

    @pytest.mark.parametrize("inp_complex", [False, True])
    @pytest.mark.parametrize("ker_complex", [False, True])
    @pytest.mark.parametrize("padding", ["valid", "same", "full"])
    @pytest.mark.parametrize("kernel_size", [1, 2, 5, 8, 100])
    def test_computation(self, device, inp_complex, ker_complex, padding, kernel_size):
        """Test the convolution calculation against np.convolve()"""
        input_length = 100
        cdtype = dtypes["double"]["torch"]["cdtype"]
        rdtype = dtypes["double"]["torch"]["dtype"]

        if inp_complex:
            inp = torch.randn(1, input_length, dtype=cdtype, device=device)
        else:
            inp = torch.randn(1, input_length, dtype=rdtype, device=device)

        if ker_complex:
            ker = torch.randn(kernel_size, dtype=cdtype, device=device)
        else:
            ker = torch.randn(kernel_size, dtype=rdtype, device=device)

        out = convolve(inp, ker, padding, precision="double")
        out_ref = np.convolve(inp.cpu().numpy()[0], ker.cpu().numpy(), mode=padding)
        max_err = np.max(np.abs(out.cpu().numpy()[0] - out_ref))
        assert max_err <= 1e-10


class TestFFT:
    """Tests for the fft function"""

    def test_normalization(self, device, precision):
        """Test that fft followed by ifft returns the original signal (within tolerance)"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(32, 64, dtype=cdtype, device=device)

        X = fft(x, precision=precision)
        x_reconstructed = ifft(X, precision=precision)

        if precision == "double":
            tol = 1e-12
        else:
            tol = 1e-5

        max_err = torch.max(torch.abs(x - x_reconstructed)).item()
        assert max_err < tol

    def test_shape(self, device, precision):
        """Test that fft preserves shape"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(32, 64, dtype=cdtype, device=device)

        X = fft(x, precision=precision)
        assert X.shape == x.shape

    def test_axis(self, device, precision):
        """Test that fft works correctly along different axes"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(8, 16, 32, dtype=cdtype, device=device)

        # Default axis=-1
        X1 = fft(x, axis=-1, precision=precision)
        assert X1.shape == x.shape

        # axis=0
        X2 = fft(x, axis=0, precision=precision)
        assert X2.shape == x.shape

        # axis=1
        X3 = fft(x, axis=1, precision=precision)
        assert X3.shape == x.shape

    def test_scaling(self, device, precision):
        """Test that the FFT is normalized by 1/sqrt(N)"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        N = 64
        x = torch.ones(N, dtype=cdtype, device=device)

        X = fft(x, precision=precision)

        # For a constant input, only the DC component should be non-zero
        # The DC component should be sqrt(N) due to the 1/sqrt(N) normalization
        expected_dc = np.sqrt(N)
        if precision == "double":
            tol = 1e-12
        else:
            tol = 1e-5

        assert abs(X[0].abs().item() - expected_dc) < tol


class TestIFFT:
    """Tests for the ifft function"""

    def test_shape(self, device, precision):
        """Test that ifft preserves shape"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        X = torch.randn(32, 64, dtype=cdtype, device=device)

        x = ifft(X, precision=precision)
        assert x.shape == X.shape

    def test_axis(self, device, precision):
        """Test that ifft works correctly along different axes"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        X = torch.randn(8, 16, 32, dtype=cdtype, device=device)

        # Default axis=-1
        x1 = ifft(X, axis=-1, precision=precision)
        assert x1.shape == X.shape

        # axis=0
        x2 = ifft(X, axis=0, precision=precision)
        assert x2.shape == X.shape


class TestEmpiricalPSD:
    """Tests for the empirical_psd function"""

    def test_output_shape(self, device, precision):
        """Test that empirical_psd returns correct shapes"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        N = 256
        x = torch.randn(100, N, dtype=cdtype, device=device)

        freqs, psd = empirical_psd(x, show=False, precision=precision)

        assert freqs.shape == (N,)
        assert psd.shape == (N,)

    def test_frequency_range(self, device, precision):
        """Test that frequency range matches the centered DFT grid"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        tol = 1e-12 if precision == "double" else 1e-5

        # Even length: [-oversampling/2, oversampling/2 - oversampling/N]
        n_even = 256
        x_even = torch.randn(100, n_even, dtype=cdtype, device=device)

        freqs, _ = empirical_psd(
            x_even, show=False, oversampling=1.0, precision=precision
        )
        assert freqs[0].item() == pytest.approx(-0.5, abs=tol)
        assert freqs[n_even // 2].item() == 0.0
        assert freqs[-1].item() == pytest.approx(0.5 - 1.0 / n_even, abs=tol)

        freqs, _ = empirical_psd(
            x_even, show=False, oversampling=2.0, precision=precision
        )
        assert freqs[0].item() == pytest.approx(-1.0, abs=tol)
        assert freqs[n_even // 2].item() == 0.0
        assert freqs[-1].item() == pytest.approx(1.0 - 2.0 / n_even, abs=tol)

        # Odd length: symmetric [-(N-1)/(2N)*osr, +(N-1)/(2N)*osr]
        n_odd = 255
        x_odd = torch.randn(16, n_odd, dtype=cdtype, device=device)
        freqs, _ = empirical_psd(
            x_odd, show=False, oversampling=1.0, precision=precision
        )
        expected_edge = ((n_odd - 1) // 2) / n_odd
        assert freqs[0].item() == pytest.approx(-expected_edge, abs=tol)
        assert freqs[n_odd // 2].item() == 0.0
        assert freqs[-1].item() == pytest.approx(expected_edge, abs=tol)

    @pytest.mark.parametrize("num_bins", [1, 2, 3, 4, 63, 64, 127, 128])
    @pytest.mark.parametrize("oversampling", [1.0, 2.0, 3.0])
    def test_dft_frequency_grid_and_dc_bin(
        self, device, precision, num_bins, oversampling
    ):
        """Test exact DFT frequency labels, DC bin placement, and symmetry"""
        rdtype = dtypes[precision]["torch"]["dtype"]
        cdtype = dtypes[precision]["torch"]["cdtype"]
        tol = 1e-12 if precision == "double" else 1e-6

        x = torch.ones(num_bins, dtype=cdtype, device=device)
        freqs, psd = empirical_psd(
            x, show=False, oversampling=oversampling, precision=precision
        )

        assert freqs.dtype == rdtype
        assert freqs.device == x.device
        assert psd.dtype == rdtype
        assert psd.device == x.device

        expected_np = np.fft.fftshift(
            np.fft.fftfreq(num_bins, d=1.0 / oversampling)
        )
        expected_sf = subcarrier_frequencies(
            num_bins, oversampling / num_bins, precision=precision, device=device
        )
        assert np.allclose(freqs.cpu().numpy(), expected_np, atol=tol, rtol=0)
        torch.testing.assert_close(freqs, expected_sf, atol=tol, rtol=0)

        # DC peak of a constant signal must be labeled with exact 0.0
        dc_idx = num_bins // 2
        assert int(torch.argmax(psd).item()) == dc_idx
        assert freqs[dc_idx].item() == 0.0

        # Non-Nyquist paired bins must be strictly antisymmetric around DC
        start = 1 if num_bins % 2 == 0 else 0
        paired = freqs[start:]
        torch.testing.assert_close(
            paired, -torch.flip(paired, dims=(0,)), atol=0, rtol=0
        )

    @pytest.mark.parametrize(
        "oversampling", [0.0, -1.0, -2.5, float("inf"), float("-inf"), float("nan")]
    )
    def test_invalid_oversampling_rejected(self, device, oversampling):
        """A non-positive or non-finite oversampling factor must be rejected"""
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="oversampling"):
            empirical_psd(x, show=False, oversampling=oversampling)

    def test_empty_input_rejected(self, device):
        """An empty signal along the FFT axis must be rejected"""
        x = torch.empty(4, 0, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="at least one sample"):
            empirical_psd(x, show=False)


class TestEmpiricalACLR:
    """Tests for the empirical_aclr function"""

    def test_output_scalar(self, device, precision):
        """Test that empirical_aclr returns a scalar"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(100, 256, dtype=cdtype, device=device)

        aclr = empirical_aclr(x, precision=precision)
        assert aclr.dim() == 0  # Scalar tensor

    def test_aclr_positive(self, device, precision):
        """Test that ACLR is positive"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(100, 256, dtype=cdtype, device=device)

        aclr = empirical_aclr(x, oversampling=2.0, precision=precision)
        assert aclr.item() > 0

    def test_fullgraph_compile(self, device, precision):
        """A valid ACLR computation must not synchronize a tensor to Python."""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(16, 128, dtype=cdtype, device=device)

        def aclr_fn(signal):
            return empirical_aclr(
                signal, oversampling=2.0, precision=precision
            )

        expected = aclr_fn(x)
        actual = torch.compile(aclr_fn, fullgraph=True)(x)

        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "oversampling", [0.0, -1.0, -2.5, float("inf"), float("-inf"), float("nan")]
    )
    def test_invalid_oversampling_rejected(self, device, oversampling):
        """A non-positive or non-finite oversampling factor must be reported.

        The frequency axis spans ``[-0.5*oversampling, 0.5*oversampling]``, so a
        negative factor reverses it and a zero factor collapses it, in both
        cases returning a plausible-looking number.
        """
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="oversampling"):
            empirical_aclr(x, oversampling=oversampling)

    @pytest.mark.parametrize(
        "f_min,f_max",
        [
            (float("-inf"), 0.5),
            (-0.5, float("inf")),
            (float("nan"), 0.5),
            (-0.5, float("nan")),
        ],
    )
    def test_non_finite_band_rejected(self, device, f_min, f_max):
        """Non-finite in-band limits must be reported."""
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="finite"):
            empirical_aclr(x, oversampling=2.0, f_min=f_min, f_max=f_max)

    @pytest.mark.parametrize("f_min,f_max", [(0.5, -0.5), (0.1, 0.1), (1.0, 0.0)])
    def test_swapped_or_empty_band_rejected(self, device, f_min, f_max):
        """A swapped or degenerate in-band must be reported, not divided by."""
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="f_min"):
            empirical_aclr(x, oversampling=2.0, f_min=f_min, f_max=f_max)

    def test_band_outside_spectrum_rejected(self, device):
        """An in-band that does not overlap the spectrum must be reported."""
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="lies outside the spectrum"):
            empirical_aclr(x, oversampling=2.0, f_min=5.0, f_max=9.0)

    def test_band_narrower_than_resolution_rejected(self, device):
        """An in-band selecting no frequency bin must be reported."""
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="no frequency bin"):
            empirical_aclr(x, oversampling=2.0, f_min=1e-9, f_max=2e-9)

    def test_empty_out_of_band_is_zero(self, device):
        """An empty out-of-band is legitimate and yields an ACLR of zero.

        This is the default configuration: at ``oversampling=1`` the spectrum
        spans exactly the in-band, so there is no out-of-band power.
        """
        x = torch.randn(16, 128, dtype=torch.complex64, device=device)

        assert empirical_aclr(x).item() == 0.0
        assert empirical_aclr(x, f_min=-9.0, f_max=9.0).item() == 0.0

    @pytest.mark.parametrize("tone_bin", [21, -21])
    def test_three_tone_exact_aclr_and_sign_symmetry(
        self, device, precision, tone_bin
    ):
        """Exact ACLR on a 3-tone signal with +/-k bin symmetry near band edge.

        For N=128 and oversampling=3, bin +/-21 sits at +/-0.4921875 (in-band)
        while bin 25 sits at 0.5859375 (out-of-band). Using linspace over
        [-1.5, 1.5] mislabeled bin +21 as +0.507874 and inflated ACLR from
        0.05 to 0.3125 (+7.96 dB) while leaving bin -21 at 0.05.
        """
        num_bins = 128
        oversampling = 3.0
        cdtype = dtypes[precision]["torch"]["cdtype"]
        tol = 1e-12 if precision == "double" else 1e-5

        spectrum = np.zeros(num_bins, dtype=np.complex128)
        spectrum[0] = 1.0
        spectrum[tone_bin] = 0.5
        spectrum[25] = 0.25
        x = torch.from_numpy(num_bins * np.fft.ifft(spectrum)).to(
            dtype=cdtype, device=device
        )

        freqs, _ = empirical_psd(
            x, show=False, oversampling=oversampling, precision=precision
        )
        assert freqs[num_bins // 2 + tone_bin].item() == pytest.approx(
            tone_bin * oversampling / num_bins, abs=tol
        )

        expected_aclr = (0.25**2) / (1.0**2 + 0.5**2)  # 0.05
        actual_aclr = empirical_aclr(
            x, oversampling=oversampling, precision=precision
        )
        assert actual_aclr.item() == pytest.approx(expected_aclr, abs=tol)

    @pytest.mark.parametrize("num_bins", [63, 64, 127, 128])
    def test_exact_aclr_even_and_odd_lengths(self, device, precision, num_bins):
        """Exact ACLR for both even and odd FFT lengths"""
        oversampling = 3.0
        cdtype = dtypes[precision]["torch"]["cdtype"]
        tol = 1e-12 if precision == "double" else 1e-5

        # Choose bins strictly inside (-0.5, 0.5) and strictly outside [-0.5, 0.5]
        k_in = int(np.floor(0.4 * num_bins / oversampling))
        k_out = int(np.ceil(0.6 * num_bins / oversampling))

        spectrum = np.zeros(num_bins, dtype=np.complex128)
        spectrum[0] = 1.0
        spectrum[k_in] = 0.5
        spectrum[-k_in] = 0.5
        spectrum[k_out] = 0.25
        spectrum[-k_out] = 0.25
        x = torch.from_numpy(num_bins * np.fft.ifft(spectrum)).to(
            dtype=cdtype, device=device
        )

        expected_aclr = (2 * 0.25**2) / (1.0**2 + 2 * 0.5**2)
        actual_aclr = empirical_aclr(
            x, oversampling=oversampling, precision=precision
        )
        assert actual_aclr.item() == pytest.approx(expected_aclr, abs=tol)

    def test_boundary_bins_included_symmetrically(self, device, precision):
        """Both edges of the documented closed band count toward in-band power."""
        num_bins = 128
        oversampling = 2.0  # df = 1/64, so k = +/-32 land exactly on +/-0.5
        cdtype = dtypes[precision]["torch"]["cdtype"]
        tol = 1e-12 if precision == "double" else 1e-5

        spectrum = np.zeros(num_bins, dtype=np.complex128)
        spectrum[0] = 1.0
        spectrum[32] = 0.5
        spectrum[-32] = 0.5
        spectrum[40] = 0.25
        x = torch.from_numpy(num_bins * np.fft.ifft(spectrum)).to(
            dtype=cdtype, device=device
        )

        expected_aclr = (0.25**2) / (1.0**2 + 2 * 0.5**2)
        actual_aclr = empirical_aclr(
            x, oversampling=oversampling, f_min=-0.5, f_max=0.5, precision=precision
        )
        assert actual_aclr.item() == pytest.approx(expected_aclr, abs=tol)

    @pytest.mark.parametrize("num_bins", [1, 2, 3])
    def test_short_lengths_dc_in_band(self, device, precision, num_bins):
        """Short spectra (N=1,2,3) place DC at 0.0 inside (-0.5, 0.5)"""
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.ones(4, num_bins, dtype=cdtype, device=device)

        assert empirical_aclr(x, oversampling=1.0, precision=precision).item() == 0.0

    @pytest.mark.parametrize("sign", [-1, 1])
    def test_pure_edge_tone(self, device, precision, sign):
        """A nonzero signal on a boundary must not yield 0/0."""
        x = torch.tensor(
            [1, sign * 1j, -1, -sign * 1j],
            dtype=dtypes[precision]["torch"]["cdtype"],
            device=device,
        ).repeat(32)
        aclr = empirical_aclr(x, oversampling=2.0, precision=precision)
        assert aclr.item() == pytest.approx(0.0, abs=1e-12)
        mixed = 1 + x + 0.5 * x.square()
        aclr = empirical_aclr(mixed, oversampling=2.0, precision=precision)
        assert aclr.item() == pytest.approx(0.125, rel=1e-5)

    def test_single_bin_dc_on_boundary(self, device):
        """DC belongs to the band even if it is the only bin at an endpoint."""
        x = torch.ones(4, 1, dtype=torch.complex64, device=device)

        assert empirical_aclr(x, f_min=0.0, f_max=0.5).item() == 0.0
        assert empirical_aclr(x, f_min=-0.5, f_max=0.0).item() == 0.0
        with pytest.raises(ValueError, match="lies outside the spectrum"):
            empirical_aclr(x, f_min=0.01, f_max=0.5)

    @pytest.mark.parametrize("num_bins", [3, 127, 128])
    def test_narrow_passband_between_adjacent_dft_bins_rejected(
        self, device, precision, num_bins
    ):
        """A closed interval strictly between two adjacent bins is rejected."""
        oversampling = 1.0 if num_bins == 3 else 3.0
        df = oversampling / num_bins
        cdtype = dtypes[precision]["torch"]["cdtype"]
        x = torch.randn(4, num_bins, dtype=cdtype, device=device)

        base_k = 0 if num_bins == 3 else 21
        with pytest.raises(ValueError, match="no frequency bin"):
            empirical_aclr(
                x,
                oversampling=oversampling,
                f_min=(base_k + 0.1) * df,
                f_max=(base_k + 0.9) * df,
                precision=precision,
            )

        # Moving the endpoints onto the two bins includes both of them.
        freqs, psd = empirical_psd(
            x, show=False, oversampling=oversampling, precision=precision
        )
        idx = 0 if num_bins == 3 else num_bins // 2 + 21
        aclr = empirical_aclr(
            x,
            oversampling=oversampling,
            f_min=freqs[idx].item(),
            f_max=freqs[idx + 1].item(),
            precision=precision,
        )
        expected = (psd[:idx].sum() + psd[idx + 2 :].sum()) / psd[idx : idx + 2].sum()
        torch.testing.assert_close(aclr, expected)

    def test_band_above_max_dft_bin_rejected(self, device):
        """An in-band above the highest even-N DFT bin (osr/2 - osr/N) is rejected"""
        x = torch.randn(4, 128, dtype=torch.complex64, device=device)

        with pytest.raises(ValueError, match="lies outside the spectrum"):
            empirical_aclr(x, oversampling=2.0, f_min=0.99, f_max=1.0)
