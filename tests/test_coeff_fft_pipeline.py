import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import get_wigner_operator
from moz.coeff_fft import coeffs_to_samples, fft_coeffs, ifft_coeffs, samples_to_coeffs
from moz.grid import SO3Grid


def _make_sample_field(nx, ny, nz, n_orient):
    x = np.arange(nx)[:, None, None, None]
    y = np.arange(ny)[None, :, None, None]
    z = np.arange(nz)[None, None, :, None]
    k = np.arange(n_orient)[None, None, None, :]
    return (x + 1) + (y - z) + 0.1j * (k + 1)


def test_shape_contracts():
    rotors = SO3Grid(32).rotors
    lmax = 2
    a_matrix, p_operator, _, _ = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=False
    )

    nx, ny, nz = 4, 3, 2
    u = _make_sample_field(nx, ny, nz, rotors.shape[0])
    coeffs = samples_to_coeffs(u, p_operator)
    assert coeffs.shape == (nx, ny, nz, a_matrix.shape[1])

    u_hat = coeffs_to_samples(coeffs, a_matrix)
    assert u_hat.shape == u.shape


def test_angular_roundtrip_consistency():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a_matrix, p_operator, _, _ = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=False
    )

    nx, ny, nz = 4, 3, 2
    x = np.arange(nx)[:, None, None, None]
    y = np.arange(ny)[None, :, None, None]
    z = np.arange(nz)[None, None, :, None]
    j = np.arange(a_matrix.shape[1])[None, None, None, :]
    coeffs = (x - 2 * y + 3 * z) + 1j * (j + 1) / 10
    u = coeffs_to_samples(coeffs, a_matrix)
    u_hat = coeffs_to_samples(samples_to_coeffs(u, p_operator), a_matrix)

    rel_err = np.linalg.norm(u - u_hat) / np.linalg.norm(u)
    assert rel_err < 1e-10


def test_fft_roundtrip_on_coeffs():
    rotors = SO3Grid(32).rotors
    lmax = 2
    a_matrix, _, _, _ = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=False
    )

    nx, ny, nz = 4, 3, 2
    x = np.arange(nx)[:, None, None, None]
    y = np.arange(ny)[None, :, None, None]
    z = np.arange(nz)[None, None, :, None]
    j = np.arange(a_matrix.shape[1])[None, None, None, :]
    coeffs = (x - 2 * y + 3 * z) + 1j * (j + 1)

    coeffs_k = fft_coeffs(coeffs)
    coeffs_rec = ifft_coeffs(coeffs_k)
    assert np.allclose(coeffs_rec, coeffs, rtol=0.0, atol=1e-12)


def test_fft_axes_skip_coeff_dimension():
    rotors = SO3Grid(32).rotors
    lmax = 2
    a_matrix, _, _, _ = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=False
    )

    nx, ny, nz = 4, 3, 2
    coeffs = np.ones((nx, ny, nz, a_matrix.shape[1]), dtype=complex)
    coeffs *= np.arange(a_matrix.shape[1])[None, None, None, :] + 1

    coeffs_k = fft_coeffs(coeffs)
    total = np.sum(np.abs(coeffs_k), axis=(0, 1, 2))
    zero_mode = np.abs(coeffs_k[0, 0, 0])
    other_modes = total - zero_mode

    assert np.allclose(other_modes, 0.0, atol=1e-12)
