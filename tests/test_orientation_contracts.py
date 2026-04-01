import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

pytest.importorskip("quaternionic")

from moz.grid import SO3Grid, rotors_to_matrices
from moz.potential import compute_interaction_at_points, sample_potential_parallel_5d


def _energy_sum_x(numbers: np.ndarray, coords: np.ndarray, r_vec=None) -> float:
    del numbers, r_vec
    return float(np.sum(coords[:, 0]))


def _assert_rotor_shape(rotors, n_orient: int) -> None:
    if hasattr(rotors, "w"):
        comps = np.stack([rotors.w, rotors.x, rotors.y, rotors.z], axis=-1)
        assert rotors.shape[0] == n_orient
        assert comps.shape == (n_orient, 4)
        return
    rotors = np.asarray(rotors)
    assert rotors.shape == (n_orient, 4)


def test_quaternion_euler_equivalence():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])
    v_numbers = np.array([1, 1])
    v_coords = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    translations = np.array([[0.2, -0.1, 0.3]])
    euler_deg = np.array([[30.0, 40.0, 10.0]])

    rot = R.from_euler("zyz", euler_deg, degrees=True)
    quat_xyzw = rot.as_quat()
    rotor_wxyz = np.array([[quat_xyzw[0, 3], quat_xyzw[0, 0], quat_xyzw[0, 1], quat_xyzw[0, 2]]])

    u_euler = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        euler_angles=euler_deg,
        energy_fn=_energy_sum_x,
        n_jobs=1,
        keepdims=True,
    )
    u_quat = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        rotors=rotor_wxyz,
        energy_fn=_energy_sum_x,
        n_jobs=1,
        keepdims=True,
    )

    assert np.allclose(u_euler, u_quat, rtol=0, atol=1e-12)


def test_grid_sampling_shape_and_orientation_axis():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])
    v_numbers = np.array([1])
    v_coords = np.array([[1.0, 0.0, 0.0]])

    r_vecs = np.zeros((2, 1, 1, 3))
    rotors = SO3Grid(4).rotors
    _assert_rotor_shape(rotors, 4)

    u_grid = sample_potential_parallel_5d(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        r_vecs,
        rotors=rotors,
        n_jobs=1,
        energy_fn=_energy_sum_x,
    )

    assert u_grid.shape == (2, 1, 1, 4)
    assert np.issubdtype(u_grid.dtype, np.floating)

    rot_mats = rotors_to_matrices(rotors)
    r_vec = r_vecs[0, 0, 0]
    first_rot = rot_mats[2]
    placed = np.dot(v_coords, first_rot.T) + r_vec
    positions = np.vstack([u_coords, placed])
    expected = _energy_sum_x(np.concatenate([u_numbers, v_numbers]), positions, r_vec=r_vec)
    assert np.allclose(u_grid[0, 0, 0, 2], expected, rtol=0, atol=1e-12)
