import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import (
    build_wigner_D_matrix,
    precompute_pinv,
    so3_analyze,
    so3_synthesize,
)
from moz.grid import SO3Grid


def test_wigner_matrix_shapes_and_determinism():
    rotors = SO3Grid(16).rotors
    lmax = 2
    a1, lmns1, _ = build_wigner_D_matrix(rotors, lmax)
    a2, lmns2, _ = build_wigner_D_matrix(rotors, lmax)

    expected_cols = sum((2 * ell + 1) ** 2 for ell in range(lmax + 1))
    assert a1.shape == (16, expected_cols)
    assert lmns1 == lmns2
    assert np.allclose(a1, a2)


def test_analysis_synthesis_roundtrip():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a, _, _ = build_wigner_D_matrix(rotors, lmax)
    p = precompute_pinv(a, svd_tol=1e-10)

    m = a.shape[1]
    c_true = np.array([(j + 1) + 1j * (j + 1) / 10 for j in range(m)], dtype=complex)
    u = so3_synthesize(c_true, a)
    c_hat = so3_analyze(u, p)
    u_hat = so3_synthesize(c_hat, a)

    rel_err = np.linalg.norm(u - u_hat) / np.linalg.norm(u)
    assert rel_err < 1e-10
    assert np.allclose(u_hat, u, rtol=1e-10, atol=1e-12)


def test_batch_support():
    rotors = SO3Grid(64).rotors
    lmax = 2
    a, _, _ = build_wigner_D_matrix(rotors, lmax)
    p = precompute_pinv(a, svd_tol=1e-10)

    m = a.shape[1]
    c_true = np.array([(j + 1) + 1j * (j + 1) / 10 for j in range(m)], dtype=complex)
    u = so3_synthesize(c_true, a)

    u_batch = np.stack([u, 2 * u], axis=0)
    c_batch = so3_analyze(u_batch, p)
    u_hat_batch = so3_synthesize(c_batch, a)

    assert c_batch.shape == (2, m)
    assert u_hat_batch.shape == (2, rotors.shape[0])
    assert np.allclose(u_hat_batch[0], u)
    assert np.allclose(u_hat_batch[1], 2 * u)
