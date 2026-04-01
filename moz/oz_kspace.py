"""k-space OZ algebra for coefficient-space correlations.

This module implements the algebraic Ornstein-Zernike (OZ) solve in
k-space for coefficient-space representations. Only the linear OZ
relation is handled here; closures and iterations are deliberately
out of scope.
"""

from __future__ import annotations

import numpy as np


def _raise_singularity_error(kind: str, index: tuple[int, ...]) -> None:
    raise FloatingPointError(
        f"OZ solve singularity detected for {kind} at index {index}."
    )


def oz_solve_diagonal(Ck: np.ndarray, rho: float, eps: float = 1e-14) -> np.ndarray:
    """Solve the diagonal k-space OZ equation.

    Parameters
    ----------
    Ck : np.ndarray
        Complex array of direct correlation coefficients with shape (..., M).
    rho : float
        Number density.
    eps : float, optional
        Singularity threshold. If ``|1 - rho * Ck| < eps`` for any entry,
        a ``FloatingPointError`` is raised with the offending index.

    Returns
    -------
    np.ndarray
        Complex array Hk with shape (..., M).

    Notes
    -----
    This assumes diagonal (decoupled) coefficients where each coefficient
    index is treated independently:

    ``Hk = Ck / (1 - rho * Ck)``.
    """
    denom = 1.0 - rho * Ck
    mask = np.abs(denom) < eps
    if np.any(mask):
        index = np.unravel_index(np.argmax(mask), mask.shape)
        _raise_singularity_error("diagonal", index)
    return Ck / denom


def oz_solve_dense(Ck: np.ndarray, rho: float, eps: float = 1e-14) -> np.ndarray:
    """Solve the dense k-space OZ equation for coupled coefficients.

    Parameters
    ----------
    Ck : np.ndarray
        Complex array with shape (..., M, M) containing dense coefficient
        matrices for each k-point.
    rho : float
        Number density.
    eps : float, optional
        Singularity threshold. If ``cond(I - rho * C) > 1 / eps`` for any
        k-point, a ``FloatingPointError`` is raised.

    Returns
    -------
    np.ndarray
        Complex array Hk with shape (..., M, M).
    """
    if Ck.ndim < 2:
        raise ValueError("Ck must have at least 2 dimensions for dense solve.")

    leading_shape = Ck.shape[:-2]
    m, n = Ck.shape[-2:]
    if m != n:
        raise ValueError("Ck must be square in its last two dimensions.")

    Ck_flat = Ck.reshape(-1, m, m)
    identity = np.eye(m, dtype=Ck.dtype)
    mat = identity[None, :, :] - rho * Ck_flat

    cond_vals = np.linalg.cond(mat)
    bad = cond_vals > (1.0 / eps)
    if np.any(bad):
        first_bad = int(np.argmax(bad))
        index = np.unravel_index(first_bad, leading_shape)
        _raise_singularity_error("dense", index)

    try:
        Hk_flat = np.linalg.solve(mat, Ck_flat)
    except np.linalg.LinAlgError as exc:
        det_vals = np.linalg.det(mat)
        singular = np.abs(det_vals) < eps
        first_bad = int(np.argmax(singular)) if np.any(singular) else 0
        index = np.unravel_index(first_bad, leading_shape)
        raise FloatingPointError(
            f"OZ solve failed for dense matrix at index {index}."
        ) from exc

    return Hk_flat.reshape(*leading_shape, m, m)


def oz_solve(
    Ck: np.ndarray,
    rho: float,
    mode: str = "diagonal",
    eps: float = 1e-14,
) -> np.ndarray:
    """Dispatch to diagonal or dense k-space OZ solver.

    Parameters
    ----------
    Ck : np.ndarray
        Complex coefficient array. For ``mode='diagonal'`` expects shape
        (..., M). For ``mode='dense'`` expects shape (..., M, M).
    rho : float
        Number density.
    mode : {'diagonal', 'dense'}, optional
        Selects the OZ solve mode.
    eps : float, optional
        Singularity threshold for the chosen solver.

    Returns
    -------
    np.ndarray
        Complex array of Hk with the same shape as ``Ck``.
    """
    if mode == "diagonal":
        return oz_solve_diagonal(Ck, rho, eps=eps)
    if mode == "dense":
        return oz_solve_dense(Ck, rho, eps=eps)
    raise ValueError(f"Unknown OZ solve mode: {mode}.")
