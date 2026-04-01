import numpy as np
import pytest

from moz.angular_wigner import get_wigner_operator, so3_analyze, so3_synthesize
from moz.grid import sample_rotors_so3


def test_wigner_roundtrip_constant_function():
    pytest.importorskip("quaternionic")
    pytest.importorskip("spherical")

    lmax = 2
    n_orient = 60
    rotors = sample_rotors_so3(n_orient)
    weights = np.full(n_orient, 1.0 / n_orient)

    A, P, lmns, _ = get_wigner_operator(rotors, lmax, w=weights, svd_tol=1e-12)

    samples = np.ones(n_orient, dtype=float)
    coeffs = so3_analyze(samples, P)
    round_trip = so3_synthesize(coeffs, A)

    np.testing.assert_allclose(round_trip.real, samples, atol=1e-8, rtol=1e-8)

    higher_l_mask = np.array([ell > 0 for ell, _, _ in lmns])
    np.testing.assert_allclose(coeffs[higher_l_mask], 0.0, atol=1e-8, rtol=1e-8)
