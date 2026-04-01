"""Spectral SO(3) OZ pipeline utilities."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from moz.angular_wigner import get_wigner_operator
from moz.coeff_fft import coeffs_to_samples, samples_to_coeffs
from moz.oz_kspace import oz_solve
from moz.spatial_backend import FFTSpatialBackend, SpatialBackend


def _num_wigner_coeffs(lmax: int) -> int:
    return sum((2 * ell + 1) ** 2 for ell in range(lmax + 1))


def _normalize_axis(axis: int, ndim: int) -> int:
    axis = int(axis)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError("axis is out of bounds for input array")
    return axis


def _remap_fft_axes(
    axes: Iterable[int],
    orient_axis: int,
    ndim: int,
) -> tuple[int, ...]:
    axes = tuple(_normalize_axis(axis, ndim) for axis in axes)
    if any(axis == orient_axis for axis in axes):
        raise ValueError("fft_axes must not include the orientation axis")
    new_order = [axis for axis in range(ndim) if axis != orient_axis] + [orient_axis]
    mapping = {orig: new_idx for new_idx, orig in enumerate(new_order)}
    return tuple(mapping[axis] for axis in axes)


def _infer_fft_axes(ndim: int, coeff_axis: int) -> tuple[int, ...]:
    coeff_axis = _normalize_axis(coeff_axis, ndim)
    return tuple(axis for axis in range(ndim) if axis != coeff_axis)


def _validate_fft_axes(axes: Iterable[int], ndim: int, coeff_axes: Iterable[int]) -> tuple[int, ...]:
    axes = tuple(_normalize_axis(axis, ndim) for axis in axes)
    if any(axis in coeff_axes for axis in axes):
        raise ValueError("fft_axes must not include coefficient axes")
    return axes


def compute_h_from_c_coeffs(
    c_coeffs: np.ndarray,
    rho: float,
    oz_mode: str = "diagonal",
    spatial_backend: SpatialBackend | None = None,
    fft_axes: Iterable[int] | None = None,
) -> np.ndarray:
    """Compute h coefficients from c coefficients via spectral OZ solve."""
    c_coeffs = np.asarray(c_coeffs)
    if c_coeffs.ndim < 1:
        raise ValueError("c_coeffs must have at least one dimension")

    if oz_mode == "dense":
        if c_coeffs.ndim < 2 or c_coeffs.shape[-2] != c_coeffs.shape[-1]:
            raise ValueError("dense OZ mode requires coefficients with shape (..., M, M)")
        if spatial_backend is None:
            if fft_axes is None:
                fft_axes = tuple(range(c_coeffs.ndim - 2))
            fft_axes = _validate_fft_axes(fft_axes, c_coeffs.ndim, (-1, -2))
            spatial_backend = FFTSpatialBackend(c_coeffs.shape[:-2], fft_axes)
        c_coeffs_k = spatial_backend.forward(c_coeffs)
        h_coeffs_k = oz_solve(c_coeffs_k, rho=rho, mode=oz_mode)
        return spatial_backend.inverse(h_coeffs_k)

    if spatial_backend is None:
        if fft_axes is None:
            fft_axes = _infer_fft_axes(c_coeffs.ndim, -1)
        fft_axes = _validate_fft_axes(fft_axes, c_coeffs.ndim, (-1,))
        spatial_backend = FFTSpatialBackend(c_coeffs.shape[:-1], fft_axes)
    c_coeffs_k = spatial_backend.forward(c_coeffs)
    h_coeffs_k = oz_solve(c_coeffs_k, rho=rho, mode=oz_mode)
    return spatial_backend.inverse(h_coeffs_k)


def compute_h_from_c_samples(
    c_samples: np.ndarray,
    rotors: np.ndarray,
    lmax: int,
    rho: float,
    *,
    w_orient: np.ndarray | None = None,
    svd_tol: float = 1e-10,
    lam: float = 0.0,
    oz_mode: str = "diagonal",
    orient_axis: int = -1,
    spatial_backend: SpatialBackend | None = None,
    fft_axes: Iterable[int] | None = None,
    cache: bool = True,
    grid_id: int | str | None = None,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Compute h(r, Ω) samples from c(r, Ω) samples via spectral OZ."""
    c_samples = np.asarray(c_samples)
    if c_samples.ndim < 1:
        raise ValueError("c_samples must have at least one dimension")

    orient_axis = _normalize_axis(orient_axis, c_samples.ndim)
    rotors = np.asarray(rotors)
    n_orient = int(rotors.shape[0])
    if c_samples.shape[orient_axis] != n_orient:
        raise ValueError("c_samples orientation axis length must match rotors length")

    c_samples_last = np.moveaxis(c_samples, orient_axis, -1)
    if spatial_backend is None:
        if fft_axes is None:
            fft_axes_mapped = _infer_fft_axes(c_samples_last.ndim, -1)
        else:
            fft_axes_mapped = _remap_fft_axes(fft_axes, orient_axis, c_samples.ndim)
        spatial_backend = FFTSpatialBackend(c_samples_last.shape[:-1], fft_axes_mapped)

    A, P, _, _ = get_wigner_operator(
        rotors,
        lmax,
        w=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        cache=cache,
        grid_id=grid_id,
    )
    expected_m = _num_wigner_coeffs(int(lmax))
    if A.shape[1] != expected_m:
        raise ValueError("lmax does not match expected Wigner coefficient count")

    C = samples_to_coeffs(c_samples_last, P)

    if oz_mode == "dense":
        H = np.empty_like(C, dtype=complex)
        dense_blocks = []
        offset = 0
        for ell in range(int(lmax) + 1):
            block_size = 2 * ell + 1
            n_entries = block_size * block_size
            block_slice = slice(offset, offset + n_entries)

            C_block = C[..., block_slice].reshape(C.shape[:-1] + (block_size, block_size))
            Ck_block = spatial_backend.forward(C_block)
            Hk_block = oz_solve(Ck_block, rho=rho, mode="dense")
            H_block = spatial_backend.inverse(Hk_block)
            H[..., block_slice] = H_block.reshape(C.shape[:-1] + (n_entries,))

            dense_blocks.append((Ck_block, Hk_block))
            offset += n_entries

        Ck = None
        Hk = None
    else:
        Ck = spatial_backend.forward(C)
        Hk = oz_solve(Ck, rho=rho, mode=oz_mode)
        H = spatial_backend.inverse(Hk)
        dense_blocks = None

    h_samples_last = coeffs_to_samples(H, A)
    h_samples = np.moveaxis(h_samples_last, -1, orient_axis)

    if return_intermediates:
        intermediates = {
            "A": A,
            "P": P,
            "C": C,
            "Ck": Ck,
            "Hk": Hk,
            "H": H,
            "dense_blocks": dense_blocks,
        }
        return h_samples, intermediates
    return h_samples


def oz_solve_gamma_wigner(
    gamma_samples: np.ndarray,
    closure,
    rotors: np.ndarray,
    lmax: int,
    rho: float,
    *,
    c_samples_input: np.ndarray | None = None,
    w_orient: np.ndarray | None = None,
    svd_tol: float = 1e-10,
    lam: float = 0.0,
    oz_mode: str = "diagonal",
    orient_axis: int = -1,
    spatial_backend: SpatialBackend | None = None,
    fft_axes: Iterable[int] | None = None,
    cache: bool = True,
    grid_id: int | str | None = None,
    return_intermediates: bool = False,
    debug: bool = False,
    debug_tol: float = 1e-10,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Compute gamma_trial via Wigner OZ pipeline without mixing."""
    if c_samples_input is not None:
        c_samples_pre = np.asarray(c_samples_input)
    else:
        c_samples_pre = np.asarray(closure.apply(gamma_samples))
    orient_axis_dbg = _normalize_axis(orient_axis, c_samples_pre.ndim)

    def _stats(tag, a):
        a = np.asarray(a)
        absmax = float(np.max(np.abs(a)))
        rms = float(np.sqrt(np.mean(np.abs(a) ** 2)))
        imax = float(np.max(np.abs(np.imag(a)))) if np.iscomplexobj(a) else 0.0
        print(f"{tag}: shape={a.shape} dtype={a.dtype} max|.|={absmax:.6e} rms|.|={rms:.6e} imag_max={imax:.6e}")

    def _diff(tag, x, y):
        d = np.asarray(x) - np.asarray(y)
        mx = float(np.max(np.abs(d)))
        rr = float(np.sqrt(np.mean(np.abs(d) ** 2)))
        print(f"{tag}: max|Δ|={mx:.6e} rms|Δ|={rr:.6e}")
        return mx, rr

    def _diff_if_exceeds(tag: str, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        d = np.asarray(x) - np.asarray(y)
        mx = float(np.max(np.abs(d)))
        rr = float(np.sqrt(np.mean(np.abs(d) ** 2)))
        if mx > debug_tol:
            _diff(tag, x, y)
        return mx, rr

    if debug:
        _stats("c_samples before OZ update", c_samples_pre)

    c_samples = c_samples_pre
    if debug:
        _stats("c_samples used in OZ update", c_samples)
        _diff("c_postprocess delta", c_samples, c_samples_pre)

    if oz_mode == "dense":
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
        gamma_trial = h_samples - c_samples
        if np.iscomplexobj(h_samples):
            h_samples = np.real_if_close(h_samples, tol=1000)
            if np.iscomplexobj(h_samples):
                h_samples = h_samples.real
        if np.iscomplexobj(gamma_trial):
            gamma_trial = np.real_if_close(gamma_trial, tol=1000)
            if np.iscomplexobj(gamma_trial):
                gamma_trial = gamma_trial.real
        if np.iscomplexobj(c_samples):
            c_samples = np.real_if_close(c_samples, tol=1000)
            if np.iscomplexobj(c_samples):
                c_samples = c_samples.real
        if return_intermediates:
            return gamma_trial, {"c": c_samples, "h": h_samples}
        return gamma_trial

    c_samples = np.asarray(c_samples)
    orient_axis = _normalize_axis(orient_axis, c_samples.ndim)
    rotors = np.asarray(rotors)
    n_orient = int(rotors.shape[0])
    if c_samples.shape[orient_axis] != n_orient:
        raise ValueError("c_samples orientation axis length must match rotors length")

    if debug and orient_axis != 0:
        print(f"oz_solve_gamma_wigner: moveaxis for orientation alignment ({orient_axis} -> -1 for coeff ops)")
    c_samples_last = np.moveaxis(c_samples, orient_axis, -1)

    if spatial_backend is None:
        if fft_axes is None:
            fft_axes_mapped = _infer_fft_axes(c_samples_last.ndim, -1)
        else:
            fft_axes_mapped = _remap_fft_axes(fft_axes, orient_axis, c_samples.ndim)
        spatial_backend = FFTSpatialBackend(c_samples_last.shape[:-1], fft_axes_mapped)

    A, P, _, _ = get_wigner_operator(
        rotors,
        lmax,
        w=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        cache=cache,
        grid_id=grid_id,
    )
    expected_m = _num_wigner_coeffs(int(lmax))
    if A.shape[1] != expected_m:
        raise ValueError("lmax does not match expected Wigner coefficient count")

    if debug:
        print("\nSTEP 4 INTERNAL TRACE (oz_solve_gamma_wigner): finding first deviation from gamma_gold")
        print(f"context: orient_axis={orient_axis}, lmax={int(lmax)}, NΩ={A.shape[0]}, M={A.shape[1]}")

    # (c) analysis
    C = samples_to_coeffs(c_samples_last, P)
    if debug:
        _stats("C_coeff analysis(c_samples)", C)

    # (d) forward transform
    Ck = spatial_backend.forward(C)
    if debug:
        _stats("Ck forward(C_coeff)", Ck)

    # (e) denominator diagnostics
    epsilon = 1e-14
    denom = 1.0 - rho * Ck
    denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
    if debug:
        min_denom_idx = np.unravel_index(int(np.argmin(np.abs(denom))), denom.shape)
        print(f"denom(1-rho*Ck): min|.|={float(np.min(np.abs(denom))):.6e} at {min_denom_idx}")

    # (f) OZ k-space update
    Gamma_k_coeff_used = rho * Ck * Ck / denom_safe
    Gamma_k = Gamma_k_coeff_used
    if debug:
        _stats("Gamma_k_coeff_used", Gamma_k_coeff_used)

    # (g) inverse in coeff space
    Gamma_coeff_r_used = spatial_backend.inverse(Gamma_k_coeff_used)
    gamma_coeffs = Gamma_coeff_r_used
    if debug:
        _stats("Gamma_coeff_r_used", Gamma_coeff_r_used)

    # Canonical synthesis from exactly the coeffs used by the return path.
    gamma_synth_used_last = coeffs_to_samples(Gamma_coeff_r_used, A)
    gamma_synth_used = np.moveaxis(gamma_synth_used_last, -1, orient_axis)
    if debug:
        _stats("gamma_synth_used", gamma_synth_used)
        coeff_back = samples_to_coeffs(np.moveaxis(gamma_synth_used, orient_axis, -1), P)
        rel = float(np.linalg.norm((coeff_back - Gamma_coeff_r_used).ravel()) / (np.linalg.norm(Gamma_coeff_r_used.ravel()) + 1e-30))
        print(f"check P(A(coeff)) rel_err={rel:.6e}")

    # internal reconstruction path used by solver (complex first)
    gamma_samples_last = coeffs_to_samples(gamma_coeffs, A)
    gamma_out = np.moveaxis(gamma_samples_last, -1, orient_axis)
    last_gamma_step_tag = "after coeffs_to_samples synthesis"
    if debug:
        _diff_if_exceeds("after synthesis (gamma_out vs gamma_synth_used)", gamma_out, gamma_synth_used)

    gamma_trial = gamma_out.real
    last_gamma_step_tag = "after real-cast"

    if debug:
        _diff_if_exceeds("after real-cast (gamma_trial vs gamma_synth_used)", gamma_trial, gamma_synth_used)

    if np.iscomplexobj(c_samples):
        c_samples = np.real_if_close(c_samples, tol=1000)
        if np.iscomplexobj(c_samples):
            c_samples = c_samples.real
    if np.iscomplexobj(gamma_coeffs):
        gamma_coeffs = np.real_if_close(gamma_coeffs, tol=1000)
        if np.iscomplexobj(gamma_coeffs):
            gamma_coeffs = gamma_coeffs.real
    if np.iscomplexobj(C):
        C = np.real_if_close(C, tol=1000)
        if np.iscomplexobj(C):
            C = C.real

    if debug:
        # Re-synthesize immediately before return from a snapshot of the exact coeffs used.
        Gamma_coeff_r_snapshot = np.array(Gamma_coeff_r_used, copy=True)
        gamma_synth_used_check = np.moveaxis(coeffs_to_samples(Gamma_coeff_r_snapshot, A), -1, orient_axis)

        gamma_return = np.asarray(gamma_trial)
        _stats("Gamma_k_coeff_used", Gamma_k_coeff_used)
        _stats("Gamma_coeff_r_used", Gamma_coeff_r_snapshot)
        _stats("gamma_synth_used", gamma_synth_used_check)
        _stats("gamma_trial_about_to_return", gamma_return)

        mx_ret, _ = _diff("CHECK return vs synth_used", gamma_return, gamma_synth_used_check)
        if mx_ret > debug_tol:
            print("FIRST MISMATCH: returned gamma != A·Gamma_coeff_r_used")
            print(f"preceding_step={last_gamma_step_tag}")
            coeff_from_return = samples_to_coeffs(np.moveaxis(gamma_trial, orient_axis, -1), P)
            _diff("coeff_from_return vs Gamma_coeff_r_used", coeff_from_return, Gamma_coeff_r_snapshot)

        # (F) general lmax invariant: projection via coeff roundtrip equals AP applied to samples.
        rng = np.random.default_rng(0)
        n_points_dbg = int(np.prod(c_samples_last.shape[:-1])) if c_samples_last.ndim > 1 else 1
        u_samples_dbg = (rng.standard_normal((A.shape[0], n_points_dbg)) + 1j * rng.standard_normal((A.shape[0], n_points_dbg))).astype(np.complex128)
        u_last_dbg = np.moveaxis(u_samples_dbg, 0, -1)  # (Np, NΩ)
        coeff_dbg = samples_to_coeffs(u_last_dbg, P)    # (Np, M)
        u_proj_last = coeffs_to_samples(coeff_dbg, A)   # (Np, NΩ)
        u_proj_dbg = np.moveaxis(u_proj_last, -1, 0)    # (NΩ, Np)
        AP = A @ P
        u_ap_dbg = AP @ u_samples_dbg
        d_proj = u_proj_dbg - u_ap_dbg
        print(
            "(F) invariant u_proj vs AP@u_samples:",
            f"max_abs={float(np.max(np.abs(d_proj))):.6e},",
            f"rms={float(np.sqrt(np.mean(np.abs(d_proj) ** 2))):.6e}",
        )

    if return_intermediates:
        return gamma_trial, {
            "c": c_samples,
            "C": C,
            "Ck": Ck,
            "Gamma_k": Gamma_k,
            "gamma_coeffs": gamma_coeffs,
        }
    return gamma_trial
