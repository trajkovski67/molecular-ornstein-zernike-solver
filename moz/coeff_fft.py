"""Spatial-grid coefficient pipeline and FFT utilities."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def samples_to_coeffs(u_samples: np.ndarray, p_operator: np.ndarray) -> np.ndarray:
    """Map sampled fields U(x,y,z,Ω) to Wigner coefficient fields C(x,y,z,M).

    Parameters
    ----------
    u_samples : ndarray, shape (..., N_orient)
        Sampled fields with spatial axes leading and orientation axis last.
    p_operator : ndarray, shape (M, N_orient)
        Pseudoinverse operator mapping samples to coefficients.

    Returns
    -------
    coeffs : ndarray, shape (..., M)
        Wigner coefficient fields.
    """
    u_samples = np.asarray(u_samples)
    p_operator = np.asarray(p_operator)
    if u_samples.ndim < 2:
        raise ValueError("u_samples must have shape (..., N_orient)")
    n_orient = u_samples.shape[-1]
    if p_operator.shape[1] != n_orient:
        raise ValueError("p_operator second dimension must match N_orient")

    spatial_shape = u_samples.shape[:-1]
    n_points = int(np.prod(spatial_shape))
    u_flat = u_samples.reshape(n_points, n_orient)
    c_flat = u_flat @ p_operator.T
    return c_flat.reshape(spatial_shape + (p_operator.shape[0],))


def coeffs_to_samples(coeffs: np.ndarray, a_matrix: np.ndarray) -> np.ndarray:
    """Map Wigner coefficient fields C(x,y,z,M) back to samples Uhat(x,y,z,Ω).

    Parameters
    ----------
    coeffs : ndarray, shape (..., M)
        Wigner coefficient fields with spatial axes leading and coefficient axis last.
    a_matrix : ndarray, shape (N_orient, M)
        Wigner-D design matrix.

    Returns
    -------
    u_hat : ndarray, shape (..., N_orient)
        Reconstructed samples on the rotor grid.
    """
    coeffs = np.asarray(coeffs)
    a_matrix = np.asarray(a_matrix)
    if coeffs.ndim < 2:
        raise ValueError("coeffs must have shape (..., M)")
    n_coeff = coeffs.shape[-1]
    if a_matrix.shape[1] != n_coeff:
        raise ValueError("a_matrix second dimension must match M")

    spatial_shape = coeffs.shape[:-1]
    n_points = int(np.prod(spatial_shape))
    c_flat = coeffs.reshape(n_points, n_coeff)
    u_flat = c_flat @ a_matrix.T
    return u_flat.reshape(spatial_shape + (a_matrix.shape[0],))


def _validate_axes(axes: Iterable[int], ndim: int) -> tuple[int, ...]:
    axes = tuple(int(axis) for axis in axes)
    if ndim == 0:
        raise ValueError("input must have at least one dimension")
    if any(axis == ndim - 1 or axis == -1 for axis in axes):
        raise ValueError("FFT axes must not include the coefficient axis")
    return axes


def fft_coeffs(coeffs: np.ndarray, axes: Iterable[int] = (0, 1, 2)) -> np.ndarray:
    """Apply FFTs over spatial axes for each coefficient component.

    Parameters
    ----------
    coeffs : ndarray, shape (..., M)
        Coefficient field with spatial axes leading.
    axes : iterable of int, optional
        Spatial axes to transform; coefficient axis is excluded.

    Returns
    -------
    coeffs_k : ndarray
        FFT of coeffs over spatial axes only.
    """
    coeffs = np.asarray(coeffs)
    fft_axes = _validate_axes(axes, coeffs.ndim)
    return np.fft.fftn(coeffs, axes=fft_axes)


def ifft_coeffs(coeffs_k: np.ndarray, axes: Iterable[int] = (0, 1, 2)) -> np.ndarray:
    """Apply inverse FFTs over spatial axes for each coefficient component.

    Parameters
    ----------
    coeffs_k : ndarray, shape (..., M)
        Fourier-space coefficient field with spatial axes leading.
    axes : iterable of int, optional
        Spatial axes to transform; coefficient axis is excluded.

    Returns
    -------
    coeffs : ndarray
        Inverse FFT of coeffs_k over spatial axes only.
    """
    coeffs_k = np.asarray(coeffs_k)
    fft_axes = _validate_axes(axes, coeffs_k.ndim)
    return np.fft.ifftn(coeffs_k, axes=fft_axes)
