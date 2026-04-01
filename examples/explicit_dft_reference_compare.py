#!/usr/bin/env python3
"""
Explicit Fourier-integral reference test for MOZ grids.

What it does:
1) Builds a Cartesian grid and a layered cavity (Lebedev) grid.
2) Evaluates a test function f(r) on both grids.
3) Computes:
   - Cartesian reference: numpy FFT (and optional explicit DFT, small sizes)
   - Layered cavity reference: explicit NU Fourier integral (type-3)
4) Compares against finufft (NUFFT type-3) on the same continuous k-grid.

This is intended to answer:
"Is my NUFFT implementation (continuous scaling, normalization) consistent
 with the explicit Fourier integrals on the same grid?"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

# Ensure repository root (containing moz) is on sys.path when run from examples/
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moz.grid import build_iswig_layers, compute_dV_cutcone, make_cartesian_grid
from moz.solver_modular import MOZSolver

try:
    import finufft
    HAVE_FINUFFT = True
except Exception:
    HAVE_FINUFFT = False


# ----------------------------
# Test function
# ----------------------------
MU = np.array([1.0, -0.5, 0.25], dtype=float)
SIGMA = 0.8

def f_gaussian(coords: np.ndarray) -> np.ndarray:
    diff = coords - MU
    r2 = np.sum(diff * diff, axis=-1)
    return np.exp(-0.5 * r2 / (SIGMA ** 2))


# ----------------------------
# k-grid helpers
# ----------------------------
def make_k_grid(coords: np.ndarray, mx: int, my: int, mz: int):
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    spans = maxs - mins
    max_abs = np.max(np.abs(coords), axis=0)
    spans = np.where(spans > 0.0, spans, 2.0 * max_abs)
    if np.any(spans <= 0.0):
        raise ValueError("Cannot infer k-grid spacing from degenerate coordinates.")

    dkx, dky, dkz = (2.0 * np.pi / spans[0],
                    2.0 * np.pi / spans[1],
                    2.0 * np.pi / spans[2])
    kx = (np.arange(mx) - mx // 2) * dkx
    ky = (np.arange(my) - my // 2) * dky
    kz = (np.arange(mz) - mz // 2) * dkz
    kxg, kyg, kzg = np.meshgrid(kx, ky, kz, indexing="ij")
    k_vol = float(dkx * dky * dkz)
    return kxg.ravel(), kyg.ravel(), kzg.ravel(), k_vol


# ----------------------------
# Explicit NU Fourier integrals
# ----------------------------
def explicit_type3_nu2k(x, y, z, f, w, kx, ky, kz, k_shape) -> np.ndarray:
    """
    Explicit type-3 transform (nonuniform points -> uniform k-grid):

      F[k] = sum_j (w_j * f_j) * exp(-i * (k·x_j))
    """
    Kflat = np.stack([kx, ky, kz], axis=-1)  # (M,3)
    pts = np.stack([x, y, z], axis=1)  # (N,3)

    # Weighted values
    a = (w * f).astype(np.complex128)  # (N,)

    phase = Kflat @ pts.T  # (M,N)
    E = np.exp(-1j * phase)  # (M,N)
    Fflat = E @ a  # (M,)
    return Fflat.reshape(k_shape)


def explicit_type3_k2nu(x, y, z, Fk, kx, ky, kz, k_vol, normalize: bool = True) -> np.ndarray:
    """
    Explicit type-3 inverse Fourier integral (k-grid -> nonuniform points):

      f_j = (1/(2π)^3) * sum_k F[k] * exp(+i * (k·x_j)) * dk^3
    """
    Kflat = np.stack([kx, ky, kz], axis=-1)  # (M,3)
    Fflat = Fk.reshape(-1).astype(np.complex128)  # (M,)

    pts = np.stack([x, y, z], axis=1)  # (N,3)
    phase = Kflat @ pts.T  # (M,N)
    E = np.exp(1j * phase)  # (M,N)
    scale = k_vol / (2.0 * np.pi) ** 3 if normalize else 1.0
    fout = (Fflat[:, None] * E).sum(axis=0) * scale  # (N,)
    return fout.real


def rms(a, b) -> float:
    d = a - b
    return float(np.sqrt(np.mean(np.abs(d) ** 2)))


def rel_rms(a, b) -> float:
    ra = float(np.sqrt(np.mean(np.abs(a) ** 2)))
    e = rms(a, b)
    return float(e / ra) if ra != 0 else np.inf


# ----------------------------
# Build grids
# ----------------------------
@dataclass
class LayeredGrid:
    coords_phys: np.ndarray  # (N,3) physical
    dV_phys: np.ndarray

def build_layered(rmax: float, n_layers: int, lebedev_order: int) -> LayeredGrid:
    centers = np.zeros((1, 3), dtype=float)
    radii = np.linspace(0.5, rmax, n_layers)
    layers_xyz, layers_area, _ = build_iswig_layers(centers, radii, lebedev_order)
    coords = np.vstack(layers_xyz)  # (N,3) physical
    dV_phys = compute_dV_cutcone(layers_xyz, layers_area, radii)  # (N,)

    return LayeredGrid(
        coords_phys=coords,
        dV_phys=dV_phys,
    )


def build_cartesian(rmax: float, n_cart: int):
    x, y, z, dx, dV = make_cartesian_grid(rmax, n_cart)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    coords = np.stack([X, Y, Z], axis=-1)
    return coords, dx, dV


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmax", type=float, default=6.0)
    ap.add_argument("--ncart", type=int, default=32)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--lebedev", type=int, default=83)
    ap.add_argument("--modes", type=int, default=24, help="mx=my=mz for reference")
    ap.add_argument("--subset", type=int, default=3000,
                    help="use only first subset points for explicit NU sums (0=all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    mx = my = mz = args.modes
    print("=== Explicit DFT reference test ===")
    print(f"rmax={args.rmax}, ncart={args.ncart}, layers={args.layers}, lebedev={args.lebedev}")
    print(f"modes=({mx},{my},{mz}), subset={args.subset}")

    # ----------------------------
    # Cartesian sanity check
    # ----------------------------
    cart_coords, dx, dV = build_cartesian(args.rmax, args.ncart)
    f_cart = f_gaussian(cart_coords)

    # MOZ padding FFT path (linear convolution behavior) sanity:
    solver_cart = MOZSolver(f_cart, beta=1.0, rho=0.0, dx=dx, dV=dV, grid_type="cartesian")
    F_cart = solver_cart._fft_3d(f_cart)
    back_cart = solver_cart._ifft_3d(F_cart)
    print("\n=== Cartesian (MOZ FFT path) ===")
    print(f"grid shape: {f_cart.shape}")
    print(f"FFT round-trip RMS err: {rms(f_cart, back_cart):.3e}  (rel={rel_rms(f_cart, back_cart):.3e})")

    # ----------------------------
    # Layered cavity explicit NU reference
    # ----------------------------
    if not HAVE_FINUFFT:
        print("\nERROR: finufft not available in this environment.")
        sys.exit(1)

    L = build_layered(args.rmax, args.layers, args.lebedev)
    coords_phys = L.coords_phys
    x = np.ascontiguousarray(coords_phys[:, 0], dtype=np.float64)
    y = np.ascontiguousarray(coords_phys[:, 1], dtype=np.float64)
    z = np.ascontiguousarray(coords_phys[:, 2], dtype=np.float64)

    f_layer = f_gaussian(L.coords_phys)  # evaluate in physical coords
    w = L.dV_phys

    N = f_layer.shape[0]
    if args.subset and args.subset > 0 and args.subset < N:
        # take a deterministic shuffled subset to avoid “first layer bias”
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(N, size=args.subset, replace=False)
        idx.sort()
        x_s, y_s, z_s = x[idx], y[idx], z[idx]
        f_s = f_layer[idx]
        w_s = w[idx]
        print("\n=== Layered cavity subset ===")
        print(f"Total points: {N:,}  Using subset: {idx.size:,}")
    else:
        x_s, y_s, z_s = x, y, z
        f_s = f_layer
        w_s = w
        print("\n=== Layered cavity full ===")
        print(f"Points: {N:,}")

    kx, ky, kz, k_vol = make_k_grid(np.stack([x_s, y_s, z_s], axis=1), mx, my, mz)
    k_shape = (mx, my, mz)

    # Finufft type-3 (reference under test)
    F_nufft = finufft.nufft3d3(
        x_s, y_s, z_s,
        (w_s * f_s).astype(np.complex128),
        kx, ky, kz,
        isign=-1, eps=1e-12
    ).reshape(k_shape)

    # Explicit type-3
    F_exp = explicit_type3_nu2k(x_s, y_s, z_s, f_s, w_s, kx, ky, kz, k_shape)

    print("\n=== Layered cavity: TYPE-3 (nu -> k) ===")
    print(f"F_exp vs F_nufft RMS err: {rms(F_exp, F_nufft):.3e}  (rel={rel_rms(F_exp, F_nufft):.3e})")

    # Type-3: back to points
    back_nufft = finufft.nufft3d3(
        kx, ky, kz,
        (F_nufft.ravel() * (k_vol / (2.0 * np.pi) ** 3)).astype(np.complex128),
        x_s, y_s, z_s,
        isign=+1, eps=1e-12
    ).real

    back_exp = explicit_type3_k2nu(x_s, y_s, z_s, F_exp, kx, ky, kz, k_vol, normalize=True)

    print("\n=== Layered cavity: TYPE-3 (k -> nu) ===")
    print(f"back_exp vs back_nufft RMS err: {rms(back_exp, back_nufft):.3e}  (rel={rel_rms(back_exp, back_nufft):.3e})")

    # Also compare to original f (note: not guaranteed to be identity unless you have enough modes / bandlimit)
    print("\n=== Layered cavity: round-trip vs original f ===")
    print(f"back_exp  vs f  RMS err: {rms(back_exp, f_s):.3e}  (rel={rel_rms(f_s, back_exp):.3e})")
    print(f"back_nufft vs f  RMS err: {rms(back_nufft, f_s):.3e}  (rel={rel_rms(f_s, back_nufft):.3e})")

    # Convolution operator check: conv = inv( F * F )
    conv_nufft = finufft.nufft3d3(
        kx, ky, kz,
        ((F_nufft * F_nufft).ravel() * (k_vol / (2.0 * np.pi) ** 3)).astype(np.complex128),
        x_s, y_s, z_s,
        isign=+1, eps=1e-12
    ).real

    conv_exp = explicit_type3_k2nu(
        x_s, y_s, z_s,
        (F_exp * F_exp),
        kx, ky, kz, k_vol, normalize=True
    )

    print("\n=== Layered cavity: convolution operator consistency ===")
    print(f"conv_exp vs conv_nufft RMS err: {rms(conv_exp, conv_nufft):.3e}  (rel={rel_rms(conv_exp, conv_nufft):.3e})")

    print("\nDone.")


if __name__ == "__main__":
    main()
