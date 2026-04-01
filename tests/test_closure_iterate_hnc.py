import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import get_wigner_operator
from moz.closure_iterate import closure_hnc, iterate_oz_hnc
from moz.coeff_fft import coeffs_to_samples
from moz.grid import SO3Grid


def test_closure_hnc_basic():
    h = np.array([-0.5, 0.0, 1.0])
    u = np.zeros_like(h)
    beta = 1.0
    c = closure_hnc(h, u, beta)
    expected = h - np.log1p(h)
    np.testing.assert_allclose(c, expected)


def test_closure_hnc_floor():
    h = np.array([-0.9999999999999])
    u = np.zeros_like(h)
    c = closure_hnc(h, u, beta=1.0)
    assert np.isfinite(c).all()


def _build_small_u_samples(rotors, lmax, nx, ny, nz):
    a_matrix, _, _, _ = get_wigner_operator(rotors, lmax, cache=False)
    x = np.arange(nx).reshape(nx, 1, 1)
    y = np.arange(ny).reshape(1, ny, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    base = 1.0e-3 * (x - 2.0 * y + 3.0 * z)
    coeffs = np.broadcast_to(base[..., None], base.shape + (a_matrix.shape[1],)).copy()
    return coeffs_to_samples(coeffs, a_matrix)


def test_iterate_oz_hnc_shapes_and_convergence():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)

    h, c, history = iterate_oz_hnc(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        mixing=0.3,
        tol=1.0e-8,
        max_iter=50,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
        return_history=True,
    )

    assert h.shape == u_samples.shape
    assert c.shape == u_samples.shape
    assert history["converged"] or history["rel"][-1] < 1.0e-8
    assert history["rel"][-1] < history["rel"][0]


def test_iterate_oz_hnc_deterministic():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)

    result1 = iterate_oz_hnc(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        mixing=0.3,
        tol=1.0e-8,
        max_iter=50,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )
    result2 = iterate_oz_hnc(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        mixing=0.3,
        tol=1.0e-8,
        max_iter=50,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )

    np.testing.assert_allclose(result1[0], result2[0])
    np.testing.assert_allclose(result1[1], result2[1])


def test_iterate_oz_hnc_mixing_edges():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)

    iterate_oz_hnc(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        mixing=1.0,
        tol=1.0e-8,
        max_iter=2,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )

    with pytest.raises(ValueError):
        iterate_oz_hnc(
            u_samples,
            rotors,
            lmax,
            rho=0.1,
            beta=1.0,
            mixing=0.0,
            orient_axis=-1,
            fft_axes=(0, 1, 2),
            cache=False,
        )
    with pytest.raises(ValueError):
        iterate_oz_hnc(
            u_samples,
            rotors,
            lmax,
            rho=0.1,
            beta=1.0,
            mixing=1.5,
            orient_axis=-1,
            fft_axes=(0, 1, 2),
            cache=False,
        )
