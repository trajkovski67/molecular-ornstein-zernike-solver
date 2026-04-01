import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import (
    build_wigner_D_matrix,
    get_wigner_operator,
    precompute_pinv,
    precompute_weighted_pinv,
)
from moz.grid import SO3Grid


def test_weighted_matches_uniform_weights():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a, _, _ = build_wigner_D_matrix(rotors, lmax)
    p0 = precompute_pinv(a, svd_tol=1e-12)

    w = np.ones(rotors.shape[0])
    pw = precompute_weighted_pinv(a, w=w, svd_tol=1e-12)

    u = np.array([(j + 1) + 1j * (j + 1) / 7 for j in range(rotors.shape[0])], dtype=complex)
    c0 = p0 @ u
    cw = pw @ u

    assert np.allclose(c0, cw, rtol=1e-10, atol=1e-10)


def test_weighted_ls_improves_bias_fit():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a, _, _ = build_wigner_D_matrix(rotors, lmax)
    p0 = precompute_pinv(a, svd_tol=1e-12)

    m = a.shape[1]
    c_true = np.array([(j + 1) + 1j * (j + 1) / 10 for j in range(m)], dtype=complex)
    u = a @ c_true

    u_biased = u.copy()
    u_biased[: rotors.shape[0] // 4] += 10.0 + 1.0j

    w = np.ones(rotors.shape[0])
    w[: rotors.shape[0] // 4] = 1e-3
    pw = precompute_weighted_pinv(a, w=w, svd_tol=1e-12)

    c_unw = p0 @ u_biased
    c_w = pw @ u_biased

    err_unw = np.linalg.norm(a @ c_unw - u) / np.linalg.norm(u)
    err_w = np.linalg.norm(a @ c_w - u) / np.linalg.norm(u)

    assert err_w <= 0.5 * err_unw


def test_cache_identity_and_variation():
    rotors = SO3Grid(64).rotors
    lmax = 2

    a1, p1, lmns1, wigner1 = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=True, grid_id="test"
    )
    a2, p2, lmns2, wigner2 = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=0.0, cache=True, grid_id="test"
    )

    assert a1 is a2
    assert p1 is p2
    assert lmns1 == lmns2
    assert wigner1 is wigner2

    _, p3, _, _ = get_wigner_operator(
        rotors, lmax, w=None, svd_tol=1e-12, lam=1e-6, cache=True, grid_id="test"
    )
    assert p3 is not p1

    w = np.ones(rotors.shape[0])
    _, p4, _, _ = get_wigner_operator(
        rotors, lmax, w=w, svd_tol=1e-12, lam=0.0, cache=True, grid_id="test"
    )
    assert p4 is not p1


def test_weight_validation_errors():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a, _, _ = build_wigner_D_matrix(rotors, lmax)

    with pytest.raises(ValueError):
        precompute_weighted_pinv(a, w=-np.ones(rotors.shape[0]))

    with pytest.raises(ValueError):
        precompute_weighted_pinv(a, w=np.ones((2, 2)))

    with pytest.raises(ValueError):
        precompute_weighted_pinv(a, w=np.zeros(rotors.shape[0]))
