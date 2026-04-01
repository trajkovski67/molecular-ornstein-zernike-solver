import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import get_wigner_operator
from moz.coeff_fft import coeffs_to_samples, fft_coeffs, ifft_coeffs
from moz.grid import SO3Grid
from moz.oz_kspace import oz_solve_dense, oz_solve_diagonal
from moz.pipeline_so3_oz import compute_h_from_c_samples
from moz.spatial_backend import FFTSpatialBackend


def _make_coeff_field(nx: int, ny: int, nz: int, n_coeff: int) -> np.ndarray:
    x = np.arange(nx)[:, None, None, None]
    y = np.arange(ny)[None, :, None, None]
    z = np.arange(nz)[None, None, :, None]
    j = np.arange(n_coeff)[None, None, None, :]
    return (x - 2 * y + 3 * z) + 1j * (j + 1) / 10.0


def test_pipeline_shape_and_axis_handling():
    n_orient = 64
    lmax = 2
    rho = 0.1
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    h_samples = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        orient_axis=-1,
        cache=False,
    )
    assert h_samples.shape == c_samples.shape

    c_samples_t = np.moveaxis(c_samples, -1, 0)
    h_samples_t = compute_h_from_c_samples(
        c_samples_t,
        rotors,
        lmax=lmax,
        rho=rho,
        orient_axis=0,
        cache=False,
    )
    assert h_samples_t.shape == c_samples_t.shape
    assert np.allclose(h_samples_t, np.moveaxis(h_samples, -1, 0))


def test_pipeline_matches_coeff_reference():
    n_orient = 64
    lmax = 2
    rho = 0.2
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    c_coeffs_k = fft_coeffs(c_coeffs)
    h_coeffs_k_ref = oz_solve_diagonal(c_coeffs_k, rho=rho)
    h_coeffs_ref = ifft_coeffs(h_coeffs_k_ref)
    h_samples_ref = coeffs_to_samples(h_coeffs_ref, A)

    h_samples = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        cache=False,
    )

    assert np.allclose(h_samples, h_samples_ref, atol=1e-10, rtol=1e-10)


def test_pipeline_fft_backend_matches_default():
    n_orient = 64
    lmax = 2
    rho = 0.2
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    h_samples_default = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        cache=False,
    )

    spatial_backend = FFTSpatialBackend(c_samples.shape[:-1], fft_axes=(0, 1, 2))
    h_samples_backend = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        spatial_backend=spatial_backend,
        cache=False,
    )

    assert np.allclose(h_samples_default, h_samples_backend, atol=1e-10, rtol=1e-10)


def test_oz_residual_in_kspace():
    n_orient = 64
    lmax = 2
    rho = 0.2
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_coeffs_k = fft_coeffs(c_coeffs)
    h_coeffs_k_ref = oz_solve_diagonal(c_coeffs_k, rho=rho)

    residual = h_coeffs_k_ref - (c_coeffs_k + rho * c_coeffs_k * h_coeffs_k_ref)
    ratio = np.linalg.norm(residual) / np.linalg.norm(h_coeffs_k_ref)
    assert ratio < 1e-12


def test_weighted_operator_pass_through():
    n_orient = 64
    lmax = 2
    rho = 0.25
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]
    weights = np.ones(n_orient, dtype=float)

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    c_coeffs_k = fft_coeffs(c_coeffs)
    h_coeffs_k_ref = oz_solve_diagonal(c_coeffs_k, rho=rho)
    h_coeffs_ref = ifft_coeffs(h_coeffs_k_ref)
    h_samples_ref = coeffs_to_samples(h_coeffs_ref, A)

    h_samples = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        w_orient=weights,
        cache=False,
    )

    assert np.allclose(h_samples, h_samples_ref, atol=1e-10, rtol=1e-10)


def test_pipeline_dense_matches_block_reference():
    n_orient = 64
    lmax = 2
    rho = 0.15
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    c_coeffs_k = fft_coeffs(c_coeffs)
    h_coeffs_k_ref = np.empty_like(c_coeffs_k)
    offset = 0
    for ell in range(lmax + 1):
        block_size = 2 * ell + 1
        n_entries = block_size * block_size
        block_slice = slice(offset, offset + n_entries)
        c_block_k = c_coeffs_k[..., block_slice].reshape(c_coeffs_k.shape[:-1] + (block_size, block_size))
        h_block_k = oz_solve_dense(c_block_k, rho=rho)
        h_coeffs_k_ref[..., block_slice] = h_block_k.reshape(c_coeffs_k.shape[:-1] + (n_entries,))
        offset += n_entries
    h_coeffs_ref = ifft_coeffs(h_coeffs_k_ref)
    h_samples_ref = coeffs_to_samples(h_coeffs_ref, A)

    h_samples = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        oz_mode="dense",
        cache=False,
    )

    assert np.allclose(h_samples, h_samples_ref, atol=1e-10, rtol=1e-10)


def test_pipeline_validation_errors():
    n_orient = 64
    lmax = 2
    rho = 0.1
    grid = SO3Grid(n_orient)
    rotors = grid.rotors
    A, _, _, _ = get_wigner_operator(rotors, lmax=lmax, w=None, cache=False)
    n_coeff = A.shape[1]

    c_coeffs = _make_coeff_field(4, 3, 2, n_coeff)
    c_samples = coeffs_to_samples(c_coeffs, A)

    with pytest.raises(ValueError):
        compute_h_from_c_samples(
            c_samples[..., :-1],
            rotors,
            lmax=lmax,
            rho=rho,
            cache=False,
        )

    with pytest.raises(ValueError):
        compute_h_from_c_samples(
            c_samples,
            rotors,
            lmax=lmax,
            rho=rho,
            w_orient=-np.ones(n_orient),
            cache=False,
        )

    # dense mode should now be accepted for coupled block solves
    h_dense = compute_h_from_c_samples(
        c_samples,
        rotors,
        lmax=lmax,
        rho=rho,
        oz_mode="dense",
        cache=False,
    )
    assert h_dense.shape == c_samples.shape
