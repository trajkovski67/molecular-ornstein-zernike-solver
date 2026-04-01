import numpy as np
import pytest

from moz.oz_kspace import oz_solve, oz_solve_dense, oz_solve_diagonal


def test_oz_diagonal_direct_formula():
    m = 5
    b = 7
    Ck = np.empty((b, m), dtype=np.complex128)
    for bi in range(b):
        for j in range(m):
            Ck[bi, j] = 0.01 * (bi + 1) + 1j * (0.001 * (j + 1))
    rho = 0.5

    Hk = oz_solve_diagonal(Ck, rho)
    expected = Ck / (1 - rho * Ck)

    np.testing.assert_allclose(Hk, expected, atol=1e-14, rtol=1e-14)


def test_oz_diagonal_residual():
    m = 5
    b = 7
    Ck = np.empty((b, m), dtype=np.complex128)
    for bi in range(b):
        for j in range(m):
            Ck[bi, j] = 0.01 * (bi + 1) + 1j * (0.001 * (j + 1))
    rho = 0.5

    Hk = oz_solve_diagonal(Ck, rho)
    residual = Hk - (Ck + rho * Ck * Hk)
    rel_norm = np.linalg.norm(residual) / np.linalg.norm(Hk)

    assert rel_norm < 1e-13


def test_oz_dense_matches_diagonal_for_diagonal_matrices():
    m = 5
    b = 4
    Ck = np.empty((b, m), dtype=np.complex128)
    for bi in range(b):
        for j in range(m):
            Ck[bi, j] = 0.02 * (bi + 1) + 1j * (0.002 * (j + 1))
    rho = 0.3

    C_dense = np.zeros((b, m, m), dtype=np.complex128)
    for bi in range(b):
        C_dense[bi] = np.diag(Ck[bi])

    H_dense = oz_solve_dense(C_dense, rho)
    H_diag = oz_solve_diagonal(Ck, rho)

    for bi in range(b):
        np.testing.assert_allclose(
            H_dense[bi], np.diag(H_diag[bi]), atol=1e-14, rtol=1e-14
        )


def test_oz_dense_residual():
    rho = 0.4
    b = 3
    m = 3
    Ck = np.zeros((b, m, m), dtype=np.complex128)
    for bi in range(b):
        a = 0.05 * (bi + 1)
        bval = 0.01 * (bi + 1)
        c = 0.02 * (bi + 1)
        Ck[bi] = np.array(
            [[a, bval, 0.0], [bval, a, 0.0], [0.0, 0.0, c]], dtype=np.complex128
        )

    Hk = oz_solve_dense(Ck, rho)

    for bi in range(b):
        C = Ck[bi]
        H = Hk[bi]
        residual = H - (C + rho * C @ H)
        assert np.max(np.abs(residual)) < 1e-12


def test_oz_singularity_handling():
    rho = 1.0
    Ck = np.zeros((2, 3), dtype=np.complex128)
    Ck[0, 0] = 1.0

    with pytest.raises(FloatingPointError):
        oz_solve_diagonal(Ck, rho)

    C_dense = np.zeros((1, 2, 2), dtype=np.complex128)
    C_dense[0] = np.eye(2, dtype=np.complex128)

    with pytest.raises(FloatingPointError):
        oz_solve_dense(C_dense, rho)


def test_oz_solve_dispatch():
    Ck = np.zeros((2, 3), dtype=np.complex128)
    rho = 0.2

    Hk = oz_solve(Ck, rho, mode="diagonal")
    assert Hk.shape == Ck.shape

    C_dense = np.zeros((2, 3, 3), dtype=np.complex128)
    H_dense = oz_solve(C_dense, rho, mode="dense")
    assert H_dense.shape == C_dense.shape
