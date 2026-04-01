import numpy as np
import pytest

pytest.importorskip("quaternionic")

from moz.grid import SO3Grid
from moz.potential import compute_interaction_at_points


def _assert_rotor_shape(rotors, n_orient: int) -> None:
    if hasattr(rotors, "w"):
        comps = np.stack([rotors.w, rotors.x, rotors.y, rotors.z], axis=-1)
        assert rotors.shape[0] == n_orient
        assert comps.shape == (n_orient, 4)
        return
    rotors = np.asarray(rotors)
    assert rotors.shape == (n_orient, 4)


def _energy_sum_x(numbers: np.ndarray, coords: np.ndarray, r_vec=None) -> float:
    del numbers, r_vec
    return float(np.sum(coords[:, 0]))


def _energy_sum_norm2(numbers: np.ndarray, coords: np.ndarray, r_vec=None) -> float:
    del numbers
    if r_vec is None:
        r_vec = np.zeros(3)
    centered = coords - r_vec
    return float(np.sum(np.einsum("ij,ij->i", centered, centered)))


def test_quaternion_rotation_changes_energy():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])
    v_numbers = np.array([1, 1])
    v_coords = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    translations = np.array([[0.0, 0.0, 0.0]])
    rotors = SO3Grid(8).rotors
    _assert_rotor_shape(rotors, 8)

    u_vals = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        rotors=rotors,
        energy_fn=_energy_sum_x,
        n_jobs=1,
    )

    assert u_vals.shape == (translations.shape[0], rotors.shape[0])
    assert np.issubdtype(u_vals.dtype, np.floating)
    assert np.ptp(u_vals[0]) > 1e-10


def test_quaternion_rotation_invariant_energy():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])
    v_numbers = np.array([1, 1])
    v_coords = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

    translations = np.array([[1.1, -0.4, 0.2]])
    rotors = SO3Grid(8).rotors
    _assert_rotor_shape(rotors, 8)

    u_vals = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        rotors=rotors,
        energy_fn=_energy_sum_norm2,
        n_jobs=1,
    )

    assert u_vals.shape == (translations.shape[0], rotors.shape[0])
    assert np.issubdtype(u_vals.dtype, np.floating)
    assert np.ptp(u_vals[0]) < 1e-12


def test_quaternion_single_orientation_matches_first():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])
    v_numbers = np.array([1, 1])
    v_coords = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    translations = np.array([[0.5, 0.4, -0.3], [0.7, -0.6, 0.8]])
    rotors = SO3Grid(8).rotors
    _assert_rotor_shape(rotors, 8)

    u_multi = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        rotors=rotors,
        energy_fn=_energy_sum_x,
        n_jobs=1,
    )
    u_single = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        rotors=rotors[:1],
        energy_fn=_energy_sum_x,
        n_jobs=1,
        keepdims=True,
    )

    assert u_multi.shape == (translations.shape[0], rotors.shape[0])
    assert u_single.shape == (translations.shape[0], 1)
    assert np.array_equal(np.isnan(u_single[:, 0]), np.isnan(u_multi[:, 0]))
    assert np.allclose(u_single[:, 0], u_multi[:, 0], rtol=0, atol=1e-12, equal_nan=True)
