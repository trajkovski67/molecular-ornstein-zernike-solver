"""Compare scalar and Wigner (lmax=0) MOZ OZ updates on the same qc-grid setup.

Run from repository root:
    python examples/compare_scalar_vs_wigner_lmax0.py
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moz.config import MOZConfig
from moz.config_qcgrid_default import create_qcgrid
from moz.grid import SO3Grid, setup_grid
from moz.io import load_molecules
from moz.pipeline_so3_oz import oz_solve_gamma_wigner
from moz.potential import compute_potential
from moz.solver_modular import MOZSolver
from moz.spatial_backend import FFTSpatialBackend


@dataclass
class IterationDiff:
    iteration: int
    u_max_abs: float
    gamma_max_abs: float
    c_max_abs: float
    C_max_abs: float
    Ck_max_abs: float
    Gamma_k_max_abs: float


def _to_real(arr: np.ndarray) -> np.ndarray:
    arr = np.real_if_close(arr, tol=1000)
    return arr.real if np.iscomplexobj(arr) else arr


def _as_oriented(arr: np.ndarray) -> np.ndarray:
    return arr[None, :] if arr.ndim == 1 else arr


def _build_solver(
    config: MOZConfig,
    u_grid: np.ndarray,
    coords: np.ndarray,
    dV: np.ndarray,
    dx: float | None,
    *,
    rotors: np.ndarray | None,
    lmax: int,
) -> MOZSolver:
    return MOZSolver(
        u_cart=u_grid,
        beta=config.thermo.beta,
        temperature_K=config.thermo.temperature,
        rho=config.thermo.density,
        dx=dx,
        dV=dV,
        grid_type=config.grid.grid_type,
        coords=coords,
        nufft_shape=(160, 160, 160),
        angular_backend=config.solver.angular_backend,
        rotors=rotors,
        lmax=lmax,
        closure=config.solver.closure,
        strategy=config.solver.strategy,
        depth=config.solver.depth,
        mixing=config.solver.mixing,
        bootstrap_mixing=config.solver.bootstrap_mixing,
        gmres_tol=config.solver.gmres_tol,
        gmres_maxiter=config.solver.gmres_maxiter,
        gmres_restart=config.solver.gmres_restart,
        use_preconditioner=config.solver.use_preconditioner,
    )


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(_to_real(a) - _to_real(b))))


def main(n_iter: int = 3, n_wigner_orientations: int = 8) -> None:
    base_config = create_qcgrid()

    config_scalar = copy.deepcopy(base_config)
    config_wigner = copy.deepcopy(base_config)

    # Keep all settings equal except orientation and lmax.
    config_scalar.rotation.enabled = False
    config_scalar.rotation.orientation_mode = "euler"
    config_scalar.rotation.n_orient = 1

    config_wigner.rotation.enabled = True
    config_wigner.rotation.orientation_mode = "quaternion"
    config_wigner.rotation.n_orient = n_wigner_orientations

    u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers, centers = load_molecules(base_config)
    grid = setup_grid(base_config, centers, atomic_numbers=u_numbers, verbose=True)
    coords = grid["coords"]
    dV = grid["dV"]
    dx = grid.get("dx")
    layers_xyz = grid.get("layers_xyz")

    euler_scalar_deg = np.array([[0.0, 0.0, 0.0]])
    so3_grid_wigner = SO3Grid(
        config_wigner.rotation.n_orientations,
        sampling_mode=config_wigner.rotation.sampling_mode,
    )

    u_scalar = compute_potential(
        config_scalar,
        coords,
        euler_scalar_deg,
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        layers_xyz,
        grid,
        so3_grid=None,
    )
    u_wigner = compute_potential(
        config_wigner,
        coords,
        None,
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        layers_xyz,
        grid,
        so3_grid=so3_grid_wigner,
    )

    solver_scalar = _build_solver(
        config_scalar,
        u_scalar,
        coords,
        dV,
        dx,
        rotors=None,
        lmax=0,
    )
    solver_wigner = _build_solver(
        config_wigner,
        u_wigner,
        coords,
        dV,
        dx,
        rotors=so3_grid_wigner.rotors,
        lmax=0,
    )

    gamma_scalar = np.zeros_like(_to_real(solver_scalar.u))
    gamma_wigner = np.zeros_like(_to_real(solver_wigner.u))

    oriented_u_scalar = _as_oriented(_to_real(solver_scalar.u))
    oriented_u_wigner = _as_oriented(_to_real(solver_wigner.u))
    broadcast_u_scalar = np.broadcast_to(oriented_u_scalar, oriented_u_wigner.shape)

    # Use FFTSpatialBackend for both paths.
    backend_scalar = FFTSpatialBackend(r_shape=gamma_scalar.shape + (1,), fft_axes=(0,))
    backend_wigner = FFTSpatialBackend(r_shape=(gamma_wigner.shape[1], 1), fft_axes=(0,))

    diffs: list[IterationDiff] = []

    print("\nComparing scalar vs Wigner(lmax=0) OZ fixed-point iterations")
    print(f"Grid points: {coords.shape[0]}")
    print(f"Wigner orientations: {config_wigner.rotation.n_orientations}")
    print(f"Iterations: {n_iter}\n")

    for it in range(1, n_iter + 1):
        c_scalar = _to_real(solver_scalar.closure.apply(gamma_scalar))
        C_scalar = c_scalar[:, None]
        Ck_scalar = backend_scalar.forward(C_scalar)
        Gamma_k_scalar = (
            solver_scalar.rho * Ck_scalar * Ck_scalar / (1.0 - solver_scalar.rho * Ck_scalar)
        )
        gamma_scalar = _to_real(backend_scalar.inverse(Gamma_k_scalar)[:, 0])

        gamma_wigner_trial, w_int = oz_solve_gamma_wigner(
            gamma_wigner,
            solver_wigner.closure,
            so3_grid_wigner.rotors,
            lmax=0,
            rho=solver_wigner.rho,
            orient_axis=0,
            spatial_backend=backend_wigner,
            oz_mode="diagonal",
            return_intermediates=True,
        )
        gamma_wigner = _to_real(gamma_wigner_trial)

        c_wigner = _to_real(w_int["c"])
        C_wigner = _to_real(w_int["C"])
        Ck_wigner = _to_real(w_int["Ck"])
        Gamma_k_wigner = _to_real(w_int["Gamma_k"])

        gamma_scalar_oriented = np.broadcast_to(gamma_scalar[None, :], gamma_wigner.shape)
        c_scalar_oriented = np.broadcast_to(c_scalar[None, :], c_wigner.shape)

        diff = IterationDiff(
            iteration=it,
            u_max_abs=_max_abs_diff(broadcast_u_scalar, oriented_u_wigner),
            gamma_max_abs=_max_abs_diff(gamma_scalar_oriented, gamma_wigner),
            c_max_abs=_max_abs_diff(c_scalar_oriented, c_wigner),
            C_max_abs=_max_abs_diff(C_scalar, C_wigner),
            Ck_max_abs=_max_abs_diff(Ck_scalar, Ck_wigner),
            Gamma_k_max_abs=_max_abs_diff(Gamma_k_scalar, Gamma_k_wigner),
        )
        diffs.append(diff)

        print(
            f"iter={it:2d} "
            f"| max|Δu|={diff.u_max_abs:.3e} "
            f"| max|Δgamma|={diff.gamma_max_abs:.3e} "
            f"| max|Δc|={diff.c_max_abs:.3e} "
            f"| max|ΔC|={diff.C_max_abs:.3e} "
            f"| max|ΔCk|={diff.Ck_max_abs:.3e} "
            f"| max|ΔGamma_k|={diff.Gamma_k_max_abs:.3e}"
        )

    print("\nFinal summary (max over all iterations):")
    print(f"  max|Δu|       = {max(d.u_max_abs for d in diffs):.6e}")
    print(f"  max|Δgamma|   = {max(d.gamma_max_abs for d in diffs):.6e}")
    print(f"  max|Δc|       = {max(d.c_max_abs for d in diffs):.6e}")
    print(f"  max|ΔC|       = {max(d.C_max_abs for d in diffs):.6e}")
    print(f"  max|ΔCk|      = {max(d.Ck_max_abs for d in diffs):.6e}")
    print(f"  max|ΔGamma_k| = {max(d.Gamma_k_max_abs for d in diffs):.6e}")


if __name__ == "__main__":
    main()
