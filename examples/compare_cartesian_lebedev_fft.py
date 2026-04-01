"""Debug helper to compare FFT/NUFFT behavior on simple test functions.

This script evaluates a shifted 3D Gaussian on both a uniform Cartesian grid
and a layered Lebedev cavity, applies forward/inverse transforms, and compares
numerical convolutions against the analytic result.  It is intended as a
minimal repro for normalization or padding issues between the FFT and NUFFT
paths.  The convolutions shown below are *linear* by emulating MOZ's default
zero-padding: the Cartesian grid uses the ``grid_type='cartesian'`` padding
behavior in :class:`MOZSolver`, and the NUFFT uses a doubled mode grid to
mirror that padding in the non-uniform pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure the repository root (containing the ``moz`` package) is on sys.path when
# the script is executed directly via ``python examples/...``.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moz.grid import build_iswig_layers, compute_dV_cutcone, make_cartesian_grid
from moz.solver_modular import MOZSolver


MU = np.array([1.0, -0.5, 0.25], dtype=float)
SIGMA = 0.8
R_MAX = 6.0
N_CART = 64
LAYER_RADII = np.linspace(0.5, R_MAX, 120)
LEBEDEV_ORDER = 107
LINEAR_MODE_MULTIPLIER = 2  # pad to 2x modes for NUFFT to mimic FFT padding


def gaussian_value(coords: np.ndarray) -> np.ndarray:
    """Evaluate the shifted 3D Gaussian exp(-|r - μ|^2 / (2σ^2))."""
    diff = coords - MU
    r2 = np.sum(diff * diff, axis=-1)
    return np.exp(-0.5 * r2 / (SIGMA ** 2))


def gaussian_self_convolution_continuous(coords: np.ndarray) -> np.ndarray:
    """Analytic self-convolution of the unnormalized Gaussian (physical).

    For ``f(r) = exp(-|r - μ|^2 / (2σ^2))``, the continuous-space convolution is
    ``((2π)^(3/2) σ^3) * exp(-|r - 2μ|^2 / (4σ^2))``.
    """
    prefactor = ((2 * np.pi) ** 1.5) * (SIGMA ** 3)
    diff = coords - 2.0 * MU
    r2 = np.sum(diff * diff, axis=-1)
    return prefactor * np.exp(-0.25 * r2 / (SIGMA ** 2))


def gaussian_self_convolution_fft_convention(coords: np.ndarray) -> np.ndarray:
    """Convolution using the FFT/NUFFT normalization used by :class:`MOZSolver`.

    The solver's forward transform multiplies by the volume element and the
    inverse omits the ``(2π)^{-3}`` factor found in the continuous transform.
    The resulting periodic convolution therefore misses a factor ``2^(3/2)``
    compared to the continuous result.
    """
    prefactor = (np.pi ** 1.5) * (SIGMA ** 3)
    diff = coords - 2.0 * MU
    r2 = np.sum(diff * diff, axis=-1)
    return prefactor * np.exp(-0.25 * r2 / (SIGMA ** 2))


def rms_error(reference: np.ndarray, trial: np.ndarray) -> float:
    diff = reference - trial
    # Use magnitude-squared for complex inputs to avoid discarding imaginary
    # parts when computing the RMS error (e.g., in k-space NUFFT comparisons).
    return float(np.sqrt(np.mean(np.abs(diff) ** 2)))


def error_and_relative(reference: np.ndarray, trial: np.ndarray) -> tuple[float, float]:
    """Return absolute RMS error and error normalized by the reference RMS."""

    err = rms_error(reference, trial)
    ref_rms = float(np.sqrt(np.mean(np.abs(reference) ** 2)))
    rel = err / ref_rms if ref_rms != 0 else np.inf
    return err, rel


def build_cartesian_field():
    # Use the padded (linear convolution) Cartesian grid that matches MOZ's
    # default solver path.  ``grid_type='cartesian'`` triggers symmetric
    # zero-padding inside MOZSolver._fft_3d/_ifft_3d so the convolution mimics a
    # linear (non-periodic) one instead of a circular wrap-around.
    x, y, z, dx, dV = make_cartesian_grid(R_MAX, N_CART)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    coords = np.stack([X, Y, Z], axis=-1)
    values = gaussian_value(coords)
    return coords, values, dx, dV


def build_layered_field():
    centers = np.zeros((1, 3), dtype=float)
    radii = np.asarray(LAYER_RADII, dtype=float)
    layers_xyz, layers_area, _ = build_iswig_layers(centers, radii, LEBEDEV_ORDER)
    coords = np.vstack(layers_xyz)
    dV = compute_dV_cutcone(layers_xyz, layers_area, radii)
    values = gaussian_value(coords)
    return coords, values, dV


def main():
    # Cartesian FFT path
    cart_coords, cart_values, dx, dV = build_cartesian_field()
    solver_cart = MOZSolver(
        cart_values, beta=1.0, rho=0.0, dx=dx, dV=dV, grid_type="cartesian"
    )
    cart_k = solver_cart._fft_3d(cart_values)
    cart_back = solver_cart._ifft_3d(cart_k)
    cart_recon_err, cart_recon_rel = error_and_relative(cart_values, cart_back)

    cart_conv = solver_cart._ifft_3d(cart_k * cart_k)
    cart_conv_true_fft = gaussian_self_convolution_fft_convention(cart_coords)
    cart_conv_true_cont = gaussian_self_convolution_continuous(cart_coords)
    cart_conv_err_fft, cart_conv_rel_fft = error_and_relative(
        cart_conv_true_fft, cart_conv
    )
    cart_conv_err_cont, cart_conv_rel_cont = error_and_relative(
        cart_conv_true_cont, cart_conv
    )

    print("Cartesian grid (FFT, zero-padded linear convolution)")
    print(f"  Grid shape       : {cart_values.shape}")
    print(
        f"  Forward+inverse RMS error : {cart_recon_err:.3e}"
        f" (rel={cart_recon_rel:.3e})"
    )
    print(
        f"  Convolution RMS error     : {cart_conv_err_fft:.3e}"
        f" (rel={cart_conv_rel_fft:.3e}, FFT-normalized, linear)"
    )
    print(
        f"  Continuous conv RMS error : {cart_conv_err_cont:.3e}"
        f" (rel={cart_conv_rel_cont:.3e})"
    )
    if cart_recon_rel < 1e-12:
        print("  ✔ FFT round-trip matches numerical precision.")

    # Reference NumPy DFT path using explicit zero-padding to double size,
    # mirroring MOZ's linear-convolution padding.  This serves as a direct
    # discrete (non-NU) transform check independent of MOZSolver internals.
    pad_width = tuple((n // 2, n // 2) for n in cart_values.shape)
    padded_cart = np.pad(cart_values, pad_width, mode="constant")
    cart_fft_np = np.fft.fftn(padded_cart)
    padded_back_np = np.fft.ifftn(cart_fft_np).real
    # Crop back to the original support to compare against the unpadded field.
    start = tuple(p[0] for p in pad_width)
    end = tuple(start[i] + cart_values.shape[i] for i in range(3))
    cart_back_np = padded_back_np[
        start[0] : end[0], start[1] : end[1], start[2] : end[2]
    ]
    cart_recon_err_np, cart_recon_rel_np = error_and_relative(
        cart_values, cart_back_np
    )

    cart_conv_np_full = np.fft.ifftn(cart_fft_np * cart_fft_np).real
    cart_conv_np = cart_conv_np_full[
        start[0] : end[0], start[1] : end[1], start[2] : end[2]
    ]
    cart_conv_err_np_fft, cart_conv_rel_np_fft = error_and_relative(
        cart_conv_true_fft, cart_conv_np
    )
    cart_conv_err_np_cont, cart_conv_rel_np_cont = error_and_relative(
        cart_conv_true_cont, cart_conv_np
    )

    print("\nNumPy DFT (explicit padding, linear convolution)")
    print(f"  Padded shape      : {padded_cart.shape}")
    print(
        f"  Forward+inverse RMS error : {cart_recon_err_np:.3e}"
        f" (rel={cart_recon_rel_np:.3e})"
    )
    print(
        f"  Convolution RMS error     : {cart_conv_err_np_fft:.3e}"
        f" (rel={cart_conv_rel_np_fft:.3e}, FFT-normalized, linear)"
    )
    print(
        f"  Continuous conv RMS error : {cart_conv_err_np_cont:.3e}"
        f" (rel={cart_conv_rel_np_cont:.3e})"
    )
    if cart_recon_rel_np < 1e-12:
        print("  ✔ NumPy DFT matches padding-based FFT reference.")

    # Layered Lebedev NUFFT path
    layered_coords, layered_values, layered_dV = build_layered_field()
    nufft_shape = tuple(LINEAR_MODE_MULTIPLIER * N_CART for _ in range(3))
    solver_layered = MOZSolver(
        layered_values,
        beta=1.0,
        rho=0.0,
        dx=None,
        dV=layered_dV,
        grid_type="layered_cavity",
        coords=layered_coords,
        nufft_shape=nufft_shape,
    )
    layered_k = solver_layered._nufft_forward(layered_values)
    layered_back = solver_layered._nufft_inverse(layered_k)
    layered_inverse_err, layered_inverse_rel = error_and_relative(
        layered_values, layered_back
    )

    # Check how much the inverse deviates by re-applying the forward NUFFT to the
    # reconstructed field.  The forward path error isolates any mismatch in the
    # NUFFT normalization or mode ordering without conflating it with the
    # inverse step.
    layered_k_roundtrip = solver_layered._nufft_forward(layered_back)
    layered_forward_err, layered_forward_rel = error_and_relative(
        layered_k, layered_k_roundtrip
    )

    layered_conv = solver_layered._nufft_inverse(layered_k * layered_k)
    layered_conv_true_fft = gaussian_self_convolution_fft_convention(layered_coords)
    layered_conv_true_cont = gaussian_self_convolution_continuous(layered_coords)
    layered_conv_err_fft, layered_conv_rel_fft = error_and_relative(
        layered_conv_true_fft, layered_conv
    )
    layered_conv_err_cont, layered_conv_rel_cont = error_and_relative(
        layered_conv_true_cont, layered_conv
    )

    print("\nLayered cavity (NUFFT)")
    print(f"  Point count      : {layered_values.shape[0]:,}")
    print(f"  NUFFT modes      : {nufft_shape}")
    print(
        f"  Inverse RMS error        : {layered_inverse_err:.3e}"
        f" (rel={layered_inverse_rel:.3e})"
    )
    print(
        f"  Forward RMS error        : {layered_forward_err:.3e}"
        f" (rel={layered_forward_rel:.3e})"
    )
    print(
        f"  Convolution RMS error     : {layered_conv_err_fft:.3e}"
        f" (rel={layered_conv_rel_fft:.3e}, FFT-normalized, linear)"
    )
    print(
        f"  Continuous conv RMS error : {layered_conv_err_cont:.3e}"
        f" (rel={layered_conv_rel_cont:.3e})"
    )
    if layered_inverse_rel > 1e-2 or layered_forward_rel > 1e-2:
        print(
            "  ⚠ NUFFT forward/inverse errors dominate; investigate scaling or mode ordering."
        )


if __name__ == "__main__":
    main()
