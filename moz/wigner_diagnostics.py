"""Utilities for compact Wigner-spectrum diagnostics."""

from __future__ import annotations

import numpy as np


def wigner_power_spectrum(
    c: np.ndarray,
    lmns: list[tuple[int, int, int]],
    lmax: int,
) -> dict[int, float]:
    """Compute per-ell power E_ell = sum_{m,n} |c_{ellmn}|^2."""
    coeffs = np.asarray(c)
    if coeffs.ndim != 1:
        raise ValueError("c must be a 1D coefficient vector")
    if coeffs.shape[0] != len(lmns):
        raise ValueError("c length must match lmns length")

    power: dict[int, float] = {ell: 0.0 for ell in range(int(lmax) + 1)}
    abs2 = np.abs(coeffs) ** 2
    for j, (ell, _, _) in enumerate(lmns):
        if 0 <= ell <= lmax:
            power[int(ell)] += float(abs2[j])
    return power


def print_wigner_power_spectrum(
    c: np.ndarray,
    lmns: list[tuple[int, int, int]],
    lmax: int,
) -> dict[int, float]:
    """Print a compact per-ell power table and isotropy-ish ratio."""
    power = wigner_power_spectrum(c, lmns, lmax)
    etot = float(sum(power.values()))

    print("\nWigner power spectrum at selected spatial point")
    print("ell | count=(2ell+1)^2 | E_ell         | f_ell         | cumulative_f")
    print("----+-------------------+---------------+---------------+--------------")

    cumulative = 0.0
    for ell in range(int(lmax) + 1):
        count = (2 * ell + 1) ** 2
        e_ell = power[ell]
        frac = 0.0 if etot == 0.0 else e_ell / etot
        cumulative += frac
        print(
            f"{ell:3d} | {count:17d} | {e_ell: .6e} | {frac: .6e} | {cumulative: .6e}"
        )

    eps = 1e-300
    e0 = power.get(0, 0.0)
    e_high = sum(power.get(ell, 0.0) for ell in range(1, int(lmax) + 1))
    ratio = e_high / (e0 + eps)
    print(f"isotropy-ish ratio R=sum(E_ell, ell>=1)/(E_0+eps): {ratio:.6e}")
    return power


def analyze_quaternion_grid_uniformity(
    rotors: np.ndarray,
    print_first: int = 10,
) -> dict[str, float]:
    """Print quaternion SO(3) grid quality/uniformity diagnostics.

    Parameters
    ----------
    rotors
        Quaternion array with shape ``(N, 4)`` in scalar-first order ``[w, x, y, z]``.
    print_first
        Number of initial quaternions to print.

    Returns
    -------
    dict
        Summary scalar metrics.
    """
    q = np.asarray(rotors, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError("rotors must have shape (N, 4) in scalar-first [w, x, y, z] format")

    n = int(q.shape[0])
    k_show = min(int(print_first), n)
    print("\nQuaternion-grid orientation diagnostics")
    print("First quaternions (scalar-first [w, x, y, z]):")
    with np.printoptions(precision=8, suppress=True):
        for i in range(k_show):
            print(f"  {i:3d}: {q[i]}")

    norms = np.linalg.norm(q, axis=1)
    norm_dev = np.abs(norms - 1.0)
    print("\nQuaternion norm checks:")
    print(f"  max | ||q||-1 |: {norm_dev.max():.6e}")
    print(f"  min | ||q||-1 |: {norm_dev.min():.6e}")

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    mats = np.empty((n, 3, 3), dtype=float)
    mats[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mats[:, 0, 1] = 2.0 * (x * y - z * w)
    mats[:, 0, 2] = 2.0 * (x * z + y * w)
    mats[:, 1, 0] = 2.0 * (x * y + z * w)
    mats[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mats[:, 1, 2] = 2.0 * (y * z - x * w)
    mats[:, 2, 0] = 2.0 * (x * z - y * w)
    mats[:, 2, 1] = 2.0 * (y * z + x * w)
    mats[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    ortho_err = np.linalg.norm(mats @ np.transpose(mats, (0, 2, 1)) - np.eye(3), axis=(1, 2))
    det_dev = np.abs(np.linalg.det(mats) - 1.0)
    print("\nRotation-matrix checks:")
    print(f"  max ||R R^T - I||_F: {ortho_err.max():.6e}")
    print(f"  max |det(R)-1|:      {det_dev.max():.6e}")

    # Pairwise chordal distances in quaternion embedding space
    diff = q[:, None, :] - q[None, :, :]
    dmat = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dmat, np.inf)
    nearest = np.min(dmat, axis=1)
    nn_mean = float(np.mean(nearest))
    nn_std = float(np.std(nearest))
    cv = nn_std / (nn_mean + 1e-300)

    print("\nNearest-neighbor chordal distance statistics:")
    print(f"  N = {n}")
    print(f"  min:  {nearest.min():.6e}")
    print(f"  max:  {nearest.max():.6e}")
    print(f"  mean: {nn_mean:.6e}")
    print(f"  std:  {nn_std:.6e}")
    print(f"  CV = std/mean: {cv:.6e}")

    try:
        from scipy.spatial.distance import pdist

        qn = q / (norms[:, None] + 1e-300)
        cosdist = pdist(qn, metric="cosine")
        hs = np.arccos(np.clip(1.0 - cosdist, -1.0, 1.0))
        print("\nBonus (SciPy): hyperspherical-distance proxy stats")
        print(f"  mean: {hs.mean():.6e}")
        print(f"  std:  {hs.std():.6e}")
    except Exception:
        print("\nBonus (SciPy): unavailable; skipping hyperspherical-distance stats")

    return {
        "n_orient": float(n),
        "norm_dev_max": float(norm_dev.max()),
        "norm_dev_min": float(norm_dev.min()),
        "ortho_err_max": float(ortho_err.max()),
        "det_dev_max": float(det_dev.max()),
        "nn_min": float(nearest.min()),
        "nn_max": float(nearest.max()),
        "nn_mean": nn_mean,
        "nn_std": nn_std,
        "nn_cv": float(cv),
    }
