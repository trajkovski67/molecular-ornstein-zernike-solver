"""Angular transform utilities for SO(3) rotor grids."""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

try:  # optional dependency
    import spherical
except ImportError:  # pragma: no cover - handled by tests
    spherical = None

Lmn = Tuple[int, int, int]
WeightsKey = Tuple[int, float, float]
CacheKey = Tuple[int, int, int, WeightsKey | None, float, float]

_CACHE_A: dict[Tuple[int, int, int], Tuple[np.ndarray, List[Lmn], "spherical.Wigner"]] = {}
_CACHE_P: dict[CacheKey, np.ndarray] = {}


def enumerate_lmn(lmax: int) -> List[Lmn]:
    """Enumerate (ell, m, n) tuples up to lmax.

    Ordering is ell=0..lmax, m=-ell..ell, n=-ell..ell.
    """
    lmns: List[Lmn] = []
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            for n in range(-ell, ell + 1):
                lmns.append((ell, m, n))
    return lmns


def _require_spherical() -> "spherical":
    if spherical is None:
        raise ImportError("spherical is required for Wigner-D evaluation")
    return spherical


def build_wigner_D_matrix(
    rotors: np.ndarray,
    lmax: int,
) -> Tuple[np.ndarray, List[Lmn], "spherical.Wigner"]:
    """Build the Wigner-D design matrix for a rotor grid.

    Parameters
    ----------
    rotors : ndarray, shape (N_orient, 4)
        Quaternionic rotors (w, x, y, z).
    lmax : int
        Maximum angular momentum.

    Returns
    -------
    A : ndarray, shape (N_orient, M)
        Complex Wigner-D design matrix.
    lmns : list[tuple[int, int, int]]
        Column mapping for (ell, m, n).
    wigner : spherical.Wigner
        Wigner helper used to evaluate D-matrices.
    """
    spherical_mod = _require_spherical()
    wigner = spherical_mod.Wigner(lmax)
    lmns = enumerate_lmn(lmax)
    rotors = np.asarray(rotors)
    n_orient = int(rotors.shape[0])
    n_cols = len(lmns)
    A = np.empty((n_orient, n_cols), dtype=complex)
    for k in range(n_orient):
        d_all = wigner.D(rotors[k])
        for j, (ell, m, n) in enumerate(lmns):
            A[k, j] = d_all[wigner.Dindex(ell, m, n)]
    return A, lmns, wigner


def precompute_pinv(
    A: np.ndarray,
    svd_tol: float = 1e-8,
    lam: float = 0.0,
) -> np.ndarray:
    """Precompute an SVD-based pseudoinverse for the design matrix.

    Parameters
    ----------
    A : ndarray, shape (N_orient, M)
        Design matrix.
    svd_tol : float, optional
        Relative cutoff for singular values (tol * s[0]).
    lam : float, optional
        Ridge regularization parameter; if > 0, uses s/(s^2 + lam).

    Returns
    -------
    P : ndarray, shape (M, N_orient)
        Pseudoinverse operator mapping samples to coefficients.
    """
    u, s, vh = np.linalg.svd(A, full_matrices=False)
    cutoff = svd_tol * s[0] if s.size else 0.0
    if lam > 0.0:
        inv_s = np.where(s > cutoff, s / (s**2 + lam), 0.0)
    else:
        inv_s = np.where(s > cutoff, 1.0 / s, 0.0)
    return (vh.conj().T * inv_s) @ u.conj().T


def _validate_weights(w: np.ndarray, n_orient: int) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or w.shape[0] != n_orient:
        raise ValueError("weights must have shape (N_orient,)")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")
    if np.any(w < 0.0):
        raise ValueError("weights must be nonnegative")
    if np.sum(w) == 0.0:
        raise ValueError("weights must have a positive sum")
    return w


def precompute_weighted_pinv(
    A: np.ndarray,
    w: np.ndarray | None = None,
    svd_tol: float = 1e-8,
    lam: float = 0.0,
) -> np.ndarray:
    """Precompute a weighted SVD-based pseudoinverse for the design matrix.

    The weighted least-squares solution minimizes ||sqrt(W) (A c - u)||_2,
    where W = diag(w). If w is None, this reduces to the unweighted pseudoinverse.

    Parameters
    ----------
    A : ndarray, shape (N_orient, M)
        Design matrix.
    w : ndarray, shape (N_orient,), optional
        Nonnegative quadrature weights. Only relative values matter.
    svd_tol : float, optional
        Relative cutoff for singular values (tol * s[0]).
    lam : float, optional
        Ridge regularization parameter; if > 0, uses s/(s^2 + lam).

    Returns
    -------
    P : ndarray, shape (M, N_orient)
        Weighted pseudoinverse operator mapping samples to coefficients.
    """
    if w is None:
        return precompute_pinv(A, svd_tol=svd_tol, lam=lam)

    w = _validate_weights(w, A.shape[0])
    sqrt_w = np.sqrt(w)
    aw = sqrt_w[:, None] * A
    u, s, vh = np.linalg.svd(aw, full_matrices=False)
    cutoff = svd_tol * s[0] if s.size else 0.0
    if lam > 0.0:
        inv_s = np.where(s > cutoff, s / (s**2 + lam), 0.0)
    else:
        inv_s = np.where(s > cutoff, 1.0 / s, 0.0)
    return (vh.conj().T * inv_s) @ (u.conj().T * sqrt_w)


def so3_analyze(u_samples: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Analyze samples on an SO(3) grid into Wigner-D coefficients.

    Parameters
    ----------
    u_samples : ndarray, shape (N_orient,) or (n_batch, N_orient)
        Samples on the rotor grid.
    P : ndarray, shape (M, N_orient)
        Pseudoinverse operator.

    Returns
    -------
    coeffs : ndarray, shape (M,) or (n_batch, M)
        Wigner-D coefficients.
    """
    u_samples = np.asarray(u_samples)
    if u_samples.ndim == 1:
        return P @ u_samples
    if u_samples.ndim == 2:
        return u_samples @ P.T
    raise ValueError("u_samples must have shape (N,) or (B, N)")


def so3_synthesize(coeffs: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Synthesize samples on an SO(3) grid from Wigner-D coefficients.

    Parameters
    ----------
    coeffs : ndarray, shape (M,) or (n_batch, M)
        Wigner-D coefficients.
    A : ndarray, shape (N_orient, M)
        Design matrix.

    Returns
    -------
    u_hat : ndarray, shape (N_orient,) or (n_batch, N_orient)
        Reconstructed samples on the rotor grid.
    """
    coeffs = np.asarray(coeffs)
    if coeffs.ndim == 1:
        return A @ coeffs
    if coeffs.ndim == 2:
        return coeffs @ A.T
    raise ValueError("coeffs must have shape (M,) or (B, M)")


def _weights_fingerprint(w: np.ndarray | None) -> WeightsKey | None:
    if w is None:
        return None
    return (int(w.shape[0]), float(np.sum(w)), float(np.dot(w, w)))


def get_wigner_operator(
    rotors: np.ndarray,
    lmax: int,
    w: np.ndarray | None = None,
    svd_tol: float = 1e-8,
    lam: float = 0.0,
    cache: bool = True,
    grid_id: int | str | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[Lmn], "spherical.Wigner"]:
    """Get (A, P, lmns, wigner) with optional caching.

    Cache key uses (N_orient, lmax, grid_id, weights_fingerprint, svd_tol, lam).
    Caching is in-memory only and not persisted across processes.
    """
    rotors = np.asarray(rotors)
    n_orient = int(rotors.shape[0])
    grid_key = grid_id if grid_id is not None else id(rotors)
    a_key = (n_orient, int(lmax), grid_key)
    if cache and a_key in _CACHE_A:
        A, lmns, wigner = _CACHE_A[a_key]
    else:
        A, lmns, wigner = build_wigner_D_matrix(rotors, lmax)
        if cache:
            _CACHE_A[a_key] = (A, lmns, wigner)

    if w is not None:
        w = _validate_weights(w, n_orient)

    weights_fp = _weights_fingerprint(w)
    p_key: CacheKey = (n_orient, int(lmax), grid_key, weights_fp, float(svd_tol), float(lam))
    if cache and p_key in _CACHE_P:
        P = _CACHE_P[p_key]
    else:
        P = precompute_weighted_pinv(A, w=w, svd_tol=svd_tol, lam=lam)
        if cache:
            _CACHE_P[p_key] = P
    return A, P, lmns, wigner


def _normalize_weights(w: np.ndarray, n_orient: int) -> np.ndarray:
    """Return normalized quadrature weights with unit sum."""
    w = _validate_weights(w, n_orient)
    w_sum = float(np.sum(w))
    if not np.isclose(w_sum, 1.0):
        w = w / w_sum
    return w


def haar_orthogonality_check(
    A: np.ndarray | None = None,
    lmns: List[Lmn] | None = None,
    w: np.ndarray | None = None,
    *,
    rotors: np.ndarray | None = None,
    lmax: int | None = None,
    wigner_kwargs: dict[str, Any] | None = None,
    warning_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Sanity-check discrete SO(3) Haar orthogonality of a Wigner-D design matrix.

    You can call this function either with ``A`` and ``lmns`` directly, or with
    ``rotors`` and ``lmax`` to build the operator internally via
    :func:`get_wigner_operator`.

    Parameters
    ----------
    A : ndarray, shape (N_orient, M), optional
        Precomputed Wigner-D design matrix.
    lmns : list[tuple[int, int, int]], optional
        Column mapping for ``A`` as ``(ell, m, n)``.
    w : ndarray, shape (N_orient,), optional
        Quadrature weights. If provided and not normalized, weights are
        internally normalized to sum to one.
    rotors : ndarray, shape (N_orient, 4), optional
        Rotor grid used to build ``A`` and ``lmns`` when they are not provided.
    lmax : int, optional
        Maximum angular momentum used with ``rotors``.
    wigner_kwargs : dict, optional
        Extra keyword arguments forwarded to :func:`get_wigner_operator` when
        building ``A`` from ``rotors``.
    warning_thresholds : dict, optional
        Optional thresholds controlling warning messages. Supported keys are
        ``offdiag_rel_frob``, ``offdiag_max``, ``cross_ell_max``, ``diag_cv`` and
        ``cond``.

    Returns
    -------
    dict
        Dictionary with Gram matrix and diagnostic metrics.
    """
    if A is None or lmns is None:
        if rotors is None or lmax is None:
            raise ValueError("provide either (A, lmns) or (rotors, lmax)")
        kwargs: dict[str, Any] = {"w": None}
        if wigner_kwargs is not None:
            kwargs.update(wigner_kwargs)
        A, _, lmns, _ = get_wigner_operator(rotors, lmax, **kwargs)

    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A must have shape (N_orient, M)")
    if lmns is None or len(lmns) != A.shape[1]:
        raise ValueError("lmns must have length equal to A.shape[1]")

    n_orient = A.shape[0]
    if w is None:
        G = (A.conj().T @ A) / float(n_orient)
        weight_note = "uniform"
    else:
        w_norm = _normalize_weights(w, n_orient)
        G = A.conj().T @ (w_norm[:, None] * A)
        weight_note = "weighted"

    ell_to_inds: dict[int, list[int]] = {}
    for j, (ell, _m, _n) in enumerate(lmns):
        ell_to_inds.setdefault(int(ell), []).append(j)

    thresholds = {
        "offdiag_rel_frob": 1e-1,
        "offdiag_max": 1e-1,
        "cross_ell_max": 1e-1,
        "diag_cv": 5e-2,
        "cond": 1e8,
    }
    if warning_thresholds:
        thresholds.update(warning_thresholds)

    print(f"[haar] N_orient={n_orient}, n_modes={A.shape[1]}, weighting={weight_note}")
    if w is not None and not np.isclose(np.sum(w), 1.0):
        print(f"[haar] NOTE: normalized input weights from sum={float(np.sum(w)):.6g} to 1")

    by_ell: dict[int, dict[str, float]] = {}
    cross_ell_max = 0.0
    sorted_ells = sorted(ell_to_inds.keys())
    for ell in sorted_ells:
        inds = np.asarray(ell_to_inds[ell], dtype=int)
        g_ell = G[np.ix_(inds, inds)]
        diag = np.real(np.diag(g_ell))
        off = g_ell - np.diag(np.diag(g_ell))
        off_max = float(np.max(np.abs(off))) if off.size else 0.0
        diag_mean = float(np.mean(diag)) if diag.size else 0.0
        diag_std = float(np.std(diag)) if diag.size else 0.0
        by_ell[ell] = {
            "diag_mean": diag_mean,
            "diag_std": diag_std,
            "offdiag_max": off_max,
            "expected_diag": 8.0 * np.pi**2 / (2 * ell + 1),
        }

        for ell2 in sorted_ells:
            if ell2 == ell:
                continue
            inds2 = np.asarray(ell_to_inds[ell2], dtype=int)
            block_max = float(np.max(np.abs(G[np.ix_(inds, inds2)])))
            cross_ell_max = max(cross_ell_max, block_max)

        print(
            "[haar] ell={:d}: diag mean={:.6g}, std={:.3g}, max|offdiag|={:.3g}, "
            "expected~{:.6g}".format(
                ell, diag_mean, diag_std, off_max, by_ell[ell]["expected_diag"]
            )
        )

    diag_mat = np.diag(np.diag(G))
    offdiag = G - diag_mat
    diag_norm = np.linalg.norm(diag_mat)
    offdiag_rel_frob = (
        float(np.linalg.norm(offdiag) / diag_norm) if diag_norm > 0.0 else float("inf")
    )
    offdiag_max = float(np.max(np.abs(offdiag))) if offdiag.size else 0.0

    svals = np.linalg.svd(A, compute_uv=False)
    cond_est = (
        float(svals[0] / svals[-1])
        if svals.size and float(np.abs(svals[-1])) > 0.0
        else float("inf")
    )

    print(f"[haar] global: rel||offdiag||_F={offdiag_rel_frob:.3g}, max|offdiag|={offdiag_max:.3g}")
    print(f"[haar] global: max|cross-ell block|={cross_ell_max:.3g}, cond(A)~{cond_est:.3g}")

    for ell, stats in by_ell.items():
        cv = stats["diag_std"] / max(abs(stats["diag_mean"]), 1e-30)
        if cv > thresholds["diag_cv"]:
            print(
                f"WARNING: ell={ell} diagonal spread is high (cv={cv:.3g}); "
                "possible non-uniform grid or inconsistent weights/normalization."
            )

    if offdiag_rel_frob > thresholds["offdiag_rel_frob"]:
        print(
            "WARNING: large relative off-diagonal Frobenius norm; design may not "
            "respect discrete Haar orthogonality."
        )
    if offdiag_max > thresholds["offdiag_max"]:
        print(
            "WARNING: large off-diagonal Gram entry; mode leakage may be significant."
        )
    if cross_ell_max > thresholds["cross_ell_max"]:
        print(
            "WARNING: cross-ell coupling detected; likely quadrature mismatch or "
            "insufficient rotational sampling."
        )
    if cond_est > thresholds["cond"]:
        print(
            "WARNING: design matrix is ill-conditioned; pseudoinverse results may be "
            "numerically unstable."
        )

    return {
        "G": G,
        "by_ell": by_ell,
        "offdiag_rel_frob": offdiag_rel_frob,
        "offdiag_max": offdiag_max,
        "cross_ell_max": cross_ell_max,
        "cond_est": cond_est,
    }
