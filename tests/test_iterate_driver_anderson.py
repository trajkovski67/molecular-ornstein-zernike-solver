import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import get_wigner_operator
from moz.closure_iterate import iterate_oz
from moz.coeff_fft import coeffs_to_samples
from moz.grid import SO3Grid


def _build_u_samples(rotors, lmax, nx, ny, nz):
    a_matrix, _, _, _ = get_wigner_operator(rotors, lmax, cache=False)
    x = np.arange(nx).reshape(nx, 1, 1)
    y = np.arange(ny).reshape(1, ny, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    base = 1.0e-3 * (x - 2.0 * y + 3.0 * z)
    coeffs = np.broadcast_to(base[..., None], base.shape + (a_matrix.shape[1],)).copy()
    return coeffs_to_samples(coeffs, a_matrix)


def test_iterate_oz_picard_anderson_shapes():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_u_samples(rotors, lmax, nx, ny, nz)

    h_pic, c_pic = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="picard",
        mixing=0.3,
        max_iter=10,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )
    h_and, c_and = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="anderson",
        mixing=0.3,
        m_hist=4,
        max_iter=10,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )

    assert h_pic.shape == u_samples.shape
    assert c_pic.shape == u_samples.shape
    assert h_and.shape == u_samples.shape
    assert c_and.shape == u_samples.shape
    assert np.isfinite(np.real(h_pic)).all()
    assert np.isfinite(np.imag(h_pic)).all()
    assert np.isfinite(np.real(c_pic)).all()
    assert np.isfinite(np.imag(c_pic)).all()
    assert np.isfinite(np.real(h_and)).all()
    assert np.isfinite(np.imag(h_and)).all()
    assert np.isfinite(np.real(c_and)).all()
    assert np.isfinite(np.imag(c_and)).all()


def test_iterate_oz_anderson_faster_residual():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_u_samples(rotors, lmax, nx, ny, nz)
    c0 = -1.0 * u_samples

    _, _, hist_pic = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="picard",
        mixing=0.3,
        max_iter=8,
        c0=c0,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
        return_history=True,
    )
    _, _, hist_and = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="anderson",
        mixing=0.3,
        m_hist=4,
        max_iter=8,
        c0=c0,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
        return_history=True,
    )

    rel_pic = hist_pic["rel"][-1]
    rel_and = hist_and["rel"][-1]
    assert rel_and <= rel_pic


def test_iterate_oz_anderson_deterministic():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_u_samples(rotors, lmax, nx, ny, nz)

    result1 = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="anderson",
        mixing=0.3,
        m_hist=4,
        max_iter=8,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )
    result2 = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="anderson",
        mixing=0.3,
        m_hist=4,
        max_iter=8,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )

    np.testing.assert_allclose(result1[0], result2[0])
    np.testing.assert_allclose(result1[1], result2[1])


def test_iterate_oz_anderson_fallback():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 3, 2, 2
    u_samples = _build_u_samples(rotors, lmax, nx, ny, nz)

    h, c, history = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="HNC",
        mixing_method="anderson",
        mixing=0.3,
        m_hist=10,
        ridge=0.0,
        max_iter=2,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
        return_history=True,
    )

    assert np.isfinite(np.real(h)).all()
    assert np.isfinite(np.imag(h)).all()
    assert np.isfinite(np.real(c)).all()
    assert np.isfinite(np.imag(c)).all()
    assert history["anderson_used"][0] is False


def test_iterate_oz_closure_dispatch_py():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_u_samples(rotors, lmax, nx, ny, nz)

    h, c = iterate_oz(
        u_samples,
        rotors,
        lmax,
        rho=0.1,
        beta=1.0,
        closure="PY",
        mixing_method="picard",
        mixing=0.3,
        max_iter=3,
        orient_axis=-1,
        fft_axes=(0, 1, 2),
        cache=False,
    )

    assert h.shape == u_samples.shape
    assert c.shape == u_samples.shape
