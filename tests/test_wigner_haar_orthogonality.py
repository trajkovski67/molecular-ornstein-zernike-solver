import numpy as np
import pytest

from moz.angular_wigner import haar_orthogonality_check


try:
    import quaternionic  # noqa: F401
    import spherical  # noqa: F401

    HAS_WIGNER_DEPS = True
except ImportError:
    HAS_WIGNER_DEPS = False


@pytest.mark.parametrize(
    "lmns",
    [
        [(0, 0, 0), (1, -1, -1), (1, -1, 0), (1, 0, -1), (1, 0, 0)],
    ],
)
def test_haar_orthogonality_check_precomputed_matrix(lmns):
    n_orient = 5
    a = np.eye(n_orient, dtype=complex)

    metrics = haar_orthogonality_check(a, lmns, w=None)

    assert np.allclose(metrics["G"], np.eye(n_orient) / n_orient)
    assert metrics["offdiag_max"] == pytest.approx(0.0)
    assert metrics["cross_ell_max"] == pytest.approx(0.0)
    assert metrics["cond_est"] == pytest.approx(1.0)


def test_haar_orthogonality_check_weight_normalization():
    a = np.eye(3, dtype=complex)
    lmns = [(0, 0, 0), (1, -1, -1), (1, -1, 0)]
    w = np.array([2.0, 2.0, 4.0])

    metrics = haar_orthogonality_check(a, lmns, w=w)

    assert np.allclose(np.diag(metrics["G"]), np.array([0.25, 0.25, 0.5]))


@pytest.mark.skipif(not HAS_WIGNER_DEPS, reason="requires quaternionic and spherical")
def test_haar_orthogonality_check_from_rotors_path():
    from moz.grid import SO3Grid

    rotors = SO3Grid(32).rotors
    out = haar_orthogonality_check(rotors=rotors, lmax=1, w=None, wigner_kwargs={"cache": False})

    assert out["G"].shape[0] == out["G"].shape[1]
    assert set(out["by_ell"].keys()) == {0, 1}
