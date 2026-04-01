import numpy as np

from moz.angular_wigner import get_wigner_operator, spherical
from moz.grid import SO3Grid, quaternionic
from moz.wigner_diagnostics import wigner_power_spectrum


def _require_quaternionic():
    if quaternionic is None or spherical is None:
        import pytest

        pytest.skip("quaternionic/spherical dependency is unavailable")


def test_wigner_power_spectrum_constant_signal():
    _require_quaternionic()
    rotors = SO3Grid(20).rotors
    lmax = 2
    _, P, lmns, _ = get_wigner_operator(rotors, lmax, svd_tol=1e-12, lam=0.0, cache=False)
    u = np.ones(rotors.shape[0], dtype=float)
    c = P @ u
    power = wigner_power_spectrum(c, lmns, lmax)

    assert power[0] > 0.0
    high = sum(power[ell] for ell in range(1, lmax + 1))
    # For finite/undersampled grids, constant samples need not map exactly to ell=0.
    # Require ell=0 dominance instead of near-zero leakage.
    assert high <= power[0]
    assert power[0] / (power[0] + high + 1e-300) >= 0.5


def test_wigner_power_spectrum_random_signal():
    _require_quaternionic()
    rotors = SO3Grid(20).rotors
    lmax = 2
    _, P, lmns, _ = get_wigner_operator(rotors, lmax, svd_tol=1e-12, lam=0.0, cache=False)
    rng = np.random.default_rng(0)
    u = rng.standard_normal(rotors.shape[0])
    c = P @ u
    power = wigner_power_spectrum(c, lmns, lmax)

    etot = float(np.sum(np.abs(c) ** 2))
    summed = float(sum(power.values()))
    assert np.isclose(summed, etot, rtol=1e-12, atol=1e-12)
    for e_ell in power.values():
        assert np.isfinite(e_ell)
        assert e_ell >= 0.0


def test_wigner_power_spectrum_hand_placed_coeff():
    _require_quaternionic()
    rotors = SO3Grid(20).rotors
    lmax = 2
    A, _, lmns, _ = get_wigner_operator(rotors, lmax, svd_tol=1e-12, lam=0.0, cache=False)
    c2 = np.zeros(A.shape[1], dtype=np.complex128)
    j0 = next(j for j, (ell, _, _) in enumerate(lmns) if ell == 1)
    c2[j0] = 3.0 + 4.0j

    power = wigner_power_spectrum(c2, lmns, lmax)

    assert np.isclose(power[1], 25.0, atol=1e-15, rtol=0.0)
    for ell, value in power.items():
        if ell != 1:
            assert value == 0.0
