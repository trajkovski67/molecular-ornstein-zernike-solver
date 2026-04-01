"""Free-energy functionals aligned with MOZ closures.

This module provides closure-specific solvation free-energy estimators that
mirror the closure logic used during iterative solves. The helpers operate on
NumPy or CuPy arrays (matching the arrays used for :mod:`moz.closures`) and
keep logarithms numerically safe when ``1 + h`` approaches zero.

Notes
-----
* ``dr`` is treated as a volume element (``dx**3`` for Cartesian grids). It is
  multiplied directly into the spatial integral, so pass the appropriate value
  for your grid dimensionality.
* ``h`` and ``c`` must share the same shape as the potential grid used during
  the solve (``(Nx, Ny, Nz)`` for isotropic systems or ``(n_orient, Nx, Ny, Nz)``
  for orientational sampling). The routines sum over all axes.
* ``rho`` is the site number density; results are returned in ``kcal/mol``
  using the specified temperature (default 298.15 K).
"""

import warnings
import numpy as np

from .closures import HAVE_CUPY, cp


# Physical constants
K_B_KCAL_PER_MOL_K = 1.98720425864083e-3  # kcal/(mol*K)
K_B_HARTREE_PER_K = 3.166811563e-6  # Hartree/K


def _array_module(arr):
    """Return NumPy or CuPy based on the input array type."""
    if HAVE_CUPY and isinstance(arr, cp.ndarray):
        return cp
    return np


def _safe_log1p(h, xp, log_epsilon):
    """Compute ``log(1+h)`` with clipping to avoid ``NaN`` near ``h=-1``."""
    h_safe = xp.clip(h, -1.0 + log_epsilon, None)
    return xp.log1p(h_safe), 1.0 + h_safe


def _hnc_integrand(h, c, xp, log_epsilon):
    """HNC free-energy density integrand (per grid point)."""
    log_g, g_safe = _safe_log1p(h, xp, log_epsilon)
    log_term = g_safe * log_g - h  # (1+h) ln(1+h) - h
    quadratic = 0.5 * h * (h - c) - c
    return quadratic + log_term


def _linearized_integrand(h, c):
    """Second-order (linear-response) integrand used by MSA and KH (γ>=0)."""
    return h * h - 0.5 * h * c - c


def compute_dG_solv(
    closure_name,
    h,
    c,
    rho,
    dr,
    *,
    py_compressibility=False,
    log_epsilon=1e-12,
    temperature_K: float = 298.15,
):
    """Compute the solvation free energy for a given closure.

    Parameters
    ----------
    closure_name : str
        Closure identifier (e.g., ``'HNC'``, ``'PY'``, ``'MSA'``, ``'KH'``, ``'RY'``, ``'BPGG'``, ``'HMSA'``, ``'VERLET'``).
    h : array_like
        Total correlation function ``h(r)``.
    c : array_like
        Direct correlation function ``c(r)``.
    rho : float
        Site number density.
    dr : float or ndarray
        Volume element for the integration grid. For uniform Cartesian grids this
        is typically ``dx**3``. For non-uniform grids, an array of per-point
        quadrature weights can be provided.
    py_compressibility : bool, optional
        When ``True`` and ``closure_name`` is ``'PY'``, use the PY
        compressibility-route estimate (non-variational). Defaults to the HNC
        functional otherwise.
    log_epsilon : float, optional
        Minimum value for ``1+h`` inside logarithms to keep ``log1p`` finite.
    temperature_K : float, optional
        Temperature in Kelvin used to convert from ``kT`` to ``kcal/mol``.

    Returns
    -------
    float
        Solvation free energy (in units of ``kcal/mol``).
    """
    xp = _array_module(h)
    h_arr = xp.asarray(h)
    c_arr = xp.asarray(c)
    gamma = h_arr - c_arr

    name = closure_name.upper()

    if name == "HNC":
        integrand = _hnc_integrand(h_arr, c_arr, xp, log_epsilon)
    elif name == "PY":
        if py_compressibility:
            warnings.warn(
                "PY compressibility-route free energy is non-variational; "
                "use with caution.",
                UserWarning,
            )
            integrand = 0.5 * gamma * gamma
        else:
            integrand = _hnc_integrand(h_arr, c_arr, xp, log_epsilon)
    elif name == "MSA":
        integrand = _linearized_integrand(h_arr, c_arr)
    elif name == "KH":
        integrand_hnc = _hnc_integrand(h_arr, c_arr, xp, log_epsilon)
        integrand_linear = _linearized_integrand(h_arr, c_arr)
        mask_negative = gamma < 0
        integrand = xp.where(mask_negative, integrand_hnc, integrand_linear)
    elif name in {"RY", "BPGG", "MS", "KHANPOUR", "ERY", "HMSA", "SMSA", "VM", "BB", "CJ", "CG", "DH", "LEE", "MVERLET", "VERLET", "MHNC"}:
        integrand = _hnc_integrand(h_arr, c_arr, xp, log_epsilon)
    else:
        raise ValueError(
            f"Unknown closure '{closure_name}'. Supported: HNC, PY, MSA, KH, RY, MS, KHANPOUR, ERY, HMSA, SMSA, VM, BB, CJ, CG, DH, LEE, MVERLET, VERLET, MHNC, BPGG."
        )

    if np.isscalar(dr):
        weight_sum = xp.sum(integrand) * float(dr)
    else:
        dr_arr = xp.asarray(dr)
        if dr_arr.shape != integrand.shape:
            dr_arr = xp.broadcast_to(dr_arr, integrand.shape)
        weight_sum = xp.sum(integrand * dr_arr)

    dG_kT = rho * weight_sum

    # Convert from dimensionless kT units to kcal/mol at the requested temperature
    kT_kcal_per_mol = K_B_KCAL_PER_MOL_K * float(temperature_K)
    return float(dG_kT) * kT_kcal_per_mol
