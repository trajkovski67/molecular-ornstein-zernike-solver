import numpy as np
import pytest

from moz.free_energy import compute_dG_solv


def test_hnc_matches_linearized_at_low_coupling():
    r = np.linspace(0.0, 1.0, 32)
    h = 1e-4 * np.exp(-r**2)
    c = 0.8 * h  # weak-coupling assumption keeps gamma small
    rho = 0.05
    dV = 0.01

    dG_hnc = compute_dG_solv("HNC", h, c, rho, dV)
    dG_linear = compute_dG_solv("MSA", h, c, rho, dV)

    assert np.isclose(dG_hnc, dG_linear, rtol=5e-3, atol=1e-12)


def test_kh_tracks_hnc_in_negative_gamma_region():
    h = -0.2 * np.ones((4,))
    c = -0.1 * np.ones((4,))
    rho = 0.1
    dV = 0.05

    dG_hnc = compute_dG_solv("HNC", h, c, rho, dV)
    dG_kh = compute_dG_solv("KH", h, c, rho, dV)

    assert np.isclose(dG_hnc, dG_kh, rtol=1e-7)


def test_safe_log_behavior_near_minus_one():
    h = np.array([-0.999999, -0.75, 0.05])
    c = 0.5 * h

    value = compute_dG_solv("HNC", h, c, rho=0.02, dr=0.02)
    assert np.isfinite(value)


def test_py_compressibility_route_warns_and_differs():
    h = np.array([0.1, 0.2, -0.05])
    c = np.array([0.05, 0.1, -0.025])
    rho = 0.2
    dV = 0.1

    default = compute_dG_solv("PY", h, c, rho, dV)
    with pytest.warns(UserWarning):
        comp_route = compute_dG_solv("PY", h, c, rho, dV, py_compressibility=True)

    assert np.isclose(default, compute_dG_solv("HNC", h, c, rho, dV))
    assert not np.isclose(default, comp_route)
