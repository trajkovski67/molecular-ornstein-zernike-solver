"""Closure-driven iteration driver for SO(3) OZ solves."""

from __future__ import annotations

from typing import Callable, Iterable

import time

import numpy as np

from moz.closures import ClosureRelation, HNCClosure, KHClosure, MSAClosure, PYClosure
from moz.pipeline_so3_oz import compute_h_from_c_samples
from moz.spatial_backend import SpatialBackend


def closure_hnc(
    h: np.ndarray,
    u: np.ndarray,
    beta: float,
    *,
    h_floor: float = -0.999999999999,
) -> np.ndarray:
    """Compute HNC direct correlation update c = h - log(1 + h) - beta * u.

    Parameters
    ----------
    h : ndarray
        Total correlation samples h(r, Ω).
    u : ndarray
        Potential samples u(r, Ω).
    beta : float
        Inverse thermal energy 1/(k_B T).
    h_floor : float, optional
        Minimum value for h when forming log1p to ensure 1 + h > 0.

    Returns
    -------
    c_new : ndarray
        Updated direct correlation samples.
    """
    h_arr = np.asarray(h)
    u_arr = np.asarray(u)
    if h_arr.shape != u_arr.shape:
        raise ValueError("h and u must have the same shape")

    if np.iscomplexobj(h_arr):
        h_real = np.maximum(h_arr.real, h_floor)
        h_clipped = h_real + 1j * h_arr.imag
    else:
        h_clipped = np.maximum(h_arr, h_floor)

    return h_arr - np.log1p(h_clipped) - beta * u_arr


def _resolve_closure(
    closure: str | ClosureRelation,
    neg_beta_u: np.ndarray,
) -> ClosureRelation:
    if isinstance(closure, ClosureRelation):
        return closure

    if not isinstance(closure, str):
        raise TypeError("closure must be a string or ClosureRelation instance")

    closure_key = closure.upper()
    closures = {
        "HNC": HNCClosure,
        "PY": PYClosure,
        "KH": KHClosure,
        "MSA": MSAClosure,
    }
    if closure_key not in closures:
        raise ValueError(
            "closure must be one of {'HNC', 'PY', 'KH', 'MSA'} or a ClosureRelation instance"
        )
    return closures[closure_key](neg_beta_u)


def iterate_oz(
    u_samples: np.ndarray,
    rotors: np.ndarray,
    lmax: int,
    rho: float,
    beta: float,
    *,
    closure: str | ClosureRelation = "HNC",
    mixing_method: str = "picard",
    mixing: float = 0.2,
    m_hist: int = 5,
    ridge: float = 1e-12,
    orient_axis: int = -1,
    spatial_backend: SpatialBackend | None = None,
    fft_axes: tuple[int, ...] | None = None,
    w_orient: np.ndarray | None = None,
    svd_tol: float = 1e-10,
    lam: float = 0.0,
    oz_mode: str = "diagonal",
    cache: bool = True,
    grid_id: int | str | None = None,
    max_iter: int = 200,
    tol: float = 1e-8,
    c0: np.ndarray | None = None,
    return_history: bool = False,
    progress_callback: Callable[
        [int, np.ndarray, np.ndarray, np.ndarray, float, float, float, float], None
    ]
    | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]:
    """Iterate closure with spectral OZ solve using Picard or Anderson mixing.

    Parameters
    ----------
    u_samples : ndarray, shape (..., NΩ)
        Sampled potential on spatial grid with orientation axis.
    rotors : ndarray, shape (NΩ, 4)
        Rotor grid quaternions.
    lmax : int
        Maximum Wigner-D degree.
    rho : float
        Number density.
    beta : float
        Inverse thermal energy 1/(k_B T).
    closure : str or ClosureRelation, optional
        Closure relation ("HNC", "PY", "KH", "MSA") or instance.
    mixing_method : str, optional
        Mixing method ("picard" or "anderson").
    mixing : float, optional
        Picard mixing parameter or Anderson damping in (0, 1].
    m_hist : int, optional
        Anderson history length.
    ridge : float, optional
        Ridge regularization for Anderson least squares.
    orient_axis : int, optional
        Axis index for orientation samples in u_samples/c_samples.
    spatial_backend : SpatialBackend, optional
        Spatial transform backend (FFT or NUFFT) for OZ convolution.
    fft_axes : tuple[int, ...], optional
        Spatial axes over which to FFT.
    w_orient : ndarray, optional
        Quadrature weights for orientations.
    svd_tol : float, optional
        SVD cutoff for Wigner operator pseudoinverse.
    lam : float, optional
        Ridge regularization for weighted pseudoinverse.
    oz_mode : str, optional
        OZ solver mode ("diagonal" or "dense").
    cache : bool, optional
        Cache Wigner operators.
    grid_id : int | str, optional
        Cache key identifier for rotor grids.
    max_iter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Relative tolerance for convergence.
    c0 : ndarray, optional
        Initial guess for c(r, Ω); defaults to -beta * u_samples.
    return_history : bool, optional
        If True, return convergence history.

    Returns
    -------
    h_samples : ndarray
        Total correlation samples.
    c_samples : ndarray
        Direct correlation samples (final iterate).
    history : dict, optional
        Convergence history with rel, n_iter, converged.
    """
    if mixing <= 0.0 or mixing > 1.0:
        raise ValueError("mixing must be in (0, 1]")
    if m_hist < 1:
        raise ValueError("m_hist must be >= 1")
    if ridge < 0.0:
        raise ValueError("ridge must be >= 0")

    mixing_method = str(mixing_method).lower()
    if mixing_method not in {"picard", "anderson"}:
        raise ValueError("mixing_method must be 'picard' or 'anderson'")

    u_samples = np.asarray(u_samples)
    if u_samples.ndim < 1:
        raise ValueError("u_samples must have at least one dimension")

    rotors = np.asarray(rotors)
    n_orient = int(rotors.shape[0])
    orient_axis = int(orient_axis)
    if orient_axis < 0:
        orient_axis += u_samples.ndim
    if orient_axis < 0 or orient_axis >= u_samples.ndim:
        raise ValueError("orient_axis is out of bounds")
    if u_samples.shape[orient_axis] != n_orient:
        raise ValueError("u_samples orientation axis length must match rotors length")

    if c0 is None:
        c_samples = -beta * u_samples
    else:
        c_samples = np.asarray(c0)
        if c_samples.shape != u_samples.shape:
            raise ValueError("c0 must have the same shape as u_samples")

    closure_obj = _resolve_closure(closure, -beta * u_samples)

    rel_history: list[float] = []
    anderson_used: list[bool] = []
    converged = False
    f_history: list[np.ndarray] = []
    g_history: list[np.ndarray] = []

    def _norm(arr: np.ndarray) -> float:
        return float(np.linalg.norm(arr.ravel()))

    for iteration in range(1, int(max_iter) + 1):
        iter_start = time.time()
        h_samples = compute_h_from_c_samples(
            c_samples,
            rotors,
            lmax,
            rho,
            w_orient=w_orient,
            svd_tol=svd_tol,
            lam=lam,
            oz_mode=oz_mode,
            orient_axis=orient_axis,
            spatial_backend=spatial_backend,
            fft_axes=fft_axes,
            cache=cache,
            grid_id=grid_id,
        )
        gamma_samples = h_samples - c_samples
        c_new = closure_obj.apply(gamma_samples)
        g_residual = c_new - c_samples
        rel = _norm(g_residual) / (_norm(c_samples) + 1.0e-16)
        rel_history.append(rel)

        if mixing_method == "picard":
            c_next = c_samples + mixing * g_residual
            anderson_used.append(False)
        else:
            used_anderson = False
            c_next = c_samples + mixing * g_residual
            f_flat = np.ravel(c_new)
            g_flat = np.ravel(g_residual)
            f_history.append(f_flat)
            g_history.append(g_flat)

            if len(g_history) >= 2:
                history_len = min(m_hist, len(g_history) - 1)
                if history_len >= 1:
                    g_recent = g_history[-(history_len + 1):]
                    f_recent = f_history[-(history_len + 1):]
                    delta_g = [g_recent[i + 1] - g_recent[i] for i in range(history_len)]
                    delta_f = [f_recent[i + 1] - f_recent[i] for i in range(history_len)]
                    delta_g_mat = np.column_stack(delta_g)
                    delta_f_mat = np.column_stack(delta_f)
                    try:
                        lhs = delta_g_mat.conj().T @ delta_g_mat
                        if ridge > 0.0:
                            lhs = lhs + ridge * np.eye(lhs.shape[0], dtype=lhs.dtype)
                        rhs = delta_g_mat.conj().T @ g_flat
                        coeffs = np.linalg.solve(lhs, rhs)
                        if not np.all(np.isfinite(coeffs)):
                            raise np.linalg.LinAlgError("non-finite Anderson coefficients")
                        f_acc = f_flat - delta_f_mat @ coeffs
                        f_acc = f_acc.reshape(c_samples.shape)
                        c_next = (1.0 - mixing) * c_samples + mixing * f_acc
                        used_anderson = True
                    except np.linalg.LinAlgError:
                        c_next = c_samples + mixing * g_residual
                        used_anderson = False

            anderson_used.append(used_anderson)

        if progress_callback is not None:
            iter_time = time.time() - iter_start
            delta_c = c_next - c_samples
            rmsd_dg = float(np.sqrt(np.mean(np.abs(delta_c) ** 2)))
            closure_residual = float(np.sqrt(np.mean(np.abs(g_residual) ** 2)))
            progress_callback(
                iteration,
                h_samples,
                c_samples,
                c_next,
                rel,
                rmsd_dg,
                closure_residual,
                iter_time,
            )

        c_samples = c_next
        if rel < tol:
            converged = True
            break

    h_samples = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax,
        rho,
        w_orient=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        oz_mode=oz_mode,
        orient_axis=orient_axis,
        fft_axes=fft_axes,
        cache=cache,
        grid_id=grid_id,
    )

    if return_history:
        history = {
            "rel": rel_history,
            "n_iter": len(rel_history),
            "converged": converged,
            "mixing_method": mixing_method,
            "anderson_used": anderson_used,
        }
        return h_samples, c_samples, history
    return h_samples, c_samples


def iterate_oz_hnc(
    u_samples: np.ndarray,
    rotors: np.ndarray,
    lmax: int,
    rho: float,
    beta: float,
    *,
    w_orient: np.ndarray | None = None,
    svd_tol: float = 1e-10,
    lam: float = 0.0,
    oz_mode: str = "diagonal",
    orient_axis: int = -1,
    fft_axes: Iterable[int] | None = None,
    cache: bool = True,
    grid_id: int | str | None = None,
    max_iter: int = 200,
    tol: float = 1e-8,
    mixing: float = 0.2,
    c0: np.ndarray | None = None,
    return_history: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]:
    """Iterate HNC closure with spectral OZ solve using Picard mixing."""
    return iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho,
        beta,
        closure="HNC",
        mixing_method="picard",
        mixing=mixing,
        orient_axis=orient_axis,
        fft_axes=None if fft_axes is None else tuple(fft_axes),
        w_orient=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        oz_mode=oz_mode,
        cache=cache,
        grid_id=grid_id,
        max_iter=max_iter,
        tol=tol,
        c0=c0,
        return_history=return_history,
    )
