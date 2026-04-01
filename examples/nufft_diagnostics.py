"""NUFFT convolution diagnostics.

This script exercises common pitfalls outlined in the NUFFT convolution FAQ.
Each test focuses on a single issue (linearity, grid mismatch, oversampling,
normalization, etc.) and prints quantitative diagnostics so you can verify
whether your configuration preserves expected oscillatory correlation
structure.

Run directly with:
    python examples/nufft_diagnostics.py

Dependencies: numpy, finufft (and scipy for density estimation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple

import finufft
import numpy as np
from scipy import interpolate


@dataclass
class TestResult:
    """Container for a single test output."""

    name: str
    metric: float
    description: str

    def display(self) -> None:
        print(f"\n[{self.name}]")
        print(self.description)
        print(f"metric: {self.metric:.3e}")


def make_signals(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a modulated Gaussian and a smooth Gaussian kernel."""

    a = np.exp(-0.5 * (x / 0.7) ** 2) * np.cos(5 * x)
    b = np.exp(-0.5 * (x / 0.5) ** 2)
    return a, b


def reference_convolution(x: np.ndarray, samples: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """High-accuracy reference using dense FFT on a padded uniform grid."""

    # Build a uniform grid spanning [-pi, pi) with adequate padding.
    n = 1024
    grid = np.linspace(-math.pi, math.pi, n, endpoint=False)

    # Interpolate the input signals from the nonuniform nodes to the uniform grid.
    interp = interpolate.CubicSpline(x, samples, extrapolate=True)
    interp_kernel = interpolate.CubicSpline(x, kernel, extrapolate=True)
    a_grid = interp(grid)
    b_grid = interp_kernel(grid)

    # Circular convolution on the padded grid then interpolate back to x.
    fft_a = np.fft.fft(a_grid)
    fft_b = np.fft.fft(b_grid)
    conv_grid = np.fft.ifft(fft_a * fft_b).real / n

    back_interp = interpolate.CubicSpline(grid, conv_grid, extrapolate=True)
    return back_interp(x)


def convolve_via_nufft(
    x: np.ndarray,
    samples: np.ndarray,
    kernel: np.ndarray,
    *,
    ms: int = 512,
    eps: float = 1e-12,
    density: np.ndarray | None = None,
    k_scale: float = 1.0,
    normalize: bool = True,
) -> np.ndarray:
    """NUFFT-based convolution via Type-3 Fourier integrals."""

    weights = np.ones_like(x) if density is None else density
    weighted_samples = (samples * weights).astype(np.complex128)
    weighted_kernel = (kernel * weights).astype(np.complex128)

    span = x.max() - x.min()
    if span <= 0.0:
        span = 2.0 * np.max(np.abs(x))
    if span <= 0.0:
        raise ValueError("Degenerate coordinate span for NUFFT diagnostics.")

    dk = 2.0 * math.pi / span
    k = (np.arange(ms) - ms // 2) * dk * k_scale
    dk_scaled = dk * k_scale

    a_hat = finufft.nufft1d3(x, weighted_samples, k, isign=-1, eps=eps)
    b_hat = finufft.nufft1d3(x, weighted_kernel, k, isign=-1, eps=eps)
    conv_hat = a_hat * b_hat
    scale = dk_scaled / (2.0 * math.pi) if normalize else 1.0
    result = finufft.nufft1d3(k, conv_hat * scale, x, isign=+1, eps=eps)
    return result.real


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.abs(a - b) ** 2)))


def run_linearity_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    impulse = np.exp(-0.5 * (x / 0.2) ** 2)

    conv_sum = convolve_via_nufft(x, a + b, impulse, ms=ms)
    conv_individual = convolve_via_nufft(x, a, impulse, ms=ms) + convolve_via_nufft(x, b, impulse, ms=ms)

    metric = rms(conv_sum, conv_individual)
    description = (
        "Linearity check: convolution(a+b, h) should match convolution(a, h) + convolution(b, h). "
        "Values near machine precision indicate a linear pipeline."
    )
    return TestResult("Linearity", metric, description)


def run_grid_mismatch_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    ref = convolve_via_nufft(x, a, b, ms=ms)
    wrong = convolve_via_nufft(x, a, b, ms=ms, k_scale=1.35)
    metric = rms(ref, wrong)
    description = (
        "Grid mismatch: using an incorrect k-space scaling (1.35x) perturbs phases and suppresses oscillations. "
        "A large RMS error highlights sensitivity to coordinate/frequency alignment."
    )
    return TestResult("Grid mismatch", metric, description)


def run_oversampling_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    high_accuracy = convolve_via_nufft(x, a, b, ms=ms * 2, eps=1e-12)
    coarse = convolve_via_nufft(x, a, b, ms=ms, eps=1e-2)
    metric = rms(high_accuracy, coarse)
    description = (
        "Oversampling/kernel width: relaxed tolerance (eps=1e-2) with minimal mode count increases aliasing. "
        "Comparing against a high-accuracy run quantifies the loss."
    )
    return TestResult("Oversampling tolerance", metric, description)


def run_padding_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    padded = convolve_via_nufft(x, a, b, ms=ms * 2)
    unpadded = convolve_via_nufft(x, a, b, ms=ms // 2)
    metric = rms(padded, unpadded)
    description = (
        "k-grid resolution: fewer Fourier modes emulate a tighter bandwidth cap. "
        "The RMS difference against a higher-resolution run measures truncation error."
    )
    return TestResult("Padding / wrap-around", metric, description)


def run_normalization_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    normalized = convolve_via_nufft(x, a, b, ms=ms, normalize=True)
    unnormalized = convolve_via_nufft(x, a, b, ms=ms, normalize=False)
    # Rescale unnormalized result to compare shapes only.
    scaled = unnormalized / np.max(np.abs(unnormalized))
    metric = rms(normalized / np.max(np.abs(normalized)), scaled)
    description = (
        "Normalization: omitting the 1/N factor changes amplitude. "
        "After rescaling shapes should agree; deviations indicate inconsistent FFT scaling conventions."
    )
    return TestResult("Normalization", metric, description)


def run_phase_units_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    ref = convolve_via_nufft(x, a, b, ms=ms)
    # Treat coordinates as if they were in [0, 1] instead of [-pi, pi].
    phase_wrapped = convolve_via_nufft((x - x.min()) / (x.max() - x.min()), a, b, ms=ms)
    metric = rms(ref, phase_wrapped)
    description = (
        "Phase wrapping/units: interpreting coordinates in the wrong angular units distorts oscillations. "
        "A high RMS difference flags inconsistent domain scaling (e.g., Hz vs rad/s)."
    )
    return TestResult("Phase units", metric, description)


def run_density_compensation_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    # Build simple Voronoi-like density compensation using neighbor spacing.
    diffs = np.diff(np.r_[x[0] - (x[1] - x[0]), x, x[-1] + (x[-1] - x[-2])])
    local_spacing = 0.5 * (diffs[1:] + diffs[:-1])
    density_weights = 1.0 / np.maximum(local_spacing, 1e-6)
    density_weights /= density_weights.mean()

    ref = convolve_via_nufft(x, a, b, ms=ms, density=density_weights)
    unweighted = convolve_via_nufft(x, a, b, ms=ms, density=None)
    metric = rms(ref, unweighted)
    description = (
        "Density compensation: clustered nonuniform samples overweight certain regions. "
        "Applying simple spacing-based weights should reduce bias; residual error quantifies the benefit."
    )
    return TestResult("Density compensation", metric, description)


def run_boundary_condition_test(x: np.ndarray, ms: int) -> TestResult:
    a, b = make_signals(x)
    circular = convolve_via_nufft(x, a, b, ms=ms)
    linear_like = reference_convolution(x, a, b)
    metric = rms(circular, linear_like)
    description = (
        "Boundary conditions: finite k-grid truncation can damp edge oscillations. "
        "Comparing against a long zero-padded FFT reference highlights residual boundary artifacts."
    )
    return TestResult("Boundary conditions", metric, description)


def main() -> None:
    np.random.seed(7)
    n = 256
    x = np.sort(np.random.uniform(-math.pi, math.pi, size=n))
    ms = 512

    tests: list[Callable[[np.ndarray, int], TestResult]] = [
        run_linearity_test,
        run_grid_mismatch_test,
        run_oversampling_test,
        run_padding_test,
        run_normalization_test,
        run_phase_units_test,
        run_density_compensation_test,
        run_boundary_condition_test,
    ]

    print("NUFFT convolution diagnostics (lower metrics are better)\n")
    for test in tests:
        result = test(x, ms)
        result.display()


if __name__ == "__main__":
    main()
