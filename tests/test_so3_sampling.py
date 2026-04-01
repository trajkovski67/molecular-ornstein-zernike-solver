import numpy as np
import pytest

pytest.importorskip("quaternionic")

from moz.grid import SO3Grid, rotors_to_array, rotors_to_matrices
from moz.potential import resolve_rotation_matrix


def _toy_potential(r_vecs: np.ndarray, rotors) -> np.ndarray:
    rot_mats = rotors_to_matrices(rotors)
    ref_vec = np.array([1.0, 0.0, 0.0])
    oriented = rot_mats @ ref_vec
    return r_vecs @ oriented.T


def test_so3_grid_reproducible():
    n_orient = 32
    grid_a = SO3Grid(n_orient)
    grid_b = SO3Grid(n_orient)

    np.testing.assert_allclose(
        rotors_to_array(grid_a.rotors),
        rotors_to_array(grid_b.rotors),
    )

    r_vecs = np.stack(
        [
            np.linspace(-1.0, 1.0, 6),
            np.linspace(0.5, -0.5, 6),
            np.ones(6),
        ],
        axis=1,
    )

    u_a = _toy_potential(r_vecs, grid_a.rotors)
    u_b = _toy_potential(r_vecs, grid_b.rotors)

    assert u_a.shape == (r_vecs.shape[0], n_orient)
    np.testing.assert_allclose(u_a, u_b)


def test_orientation_index_and_rotor_equivalence():
    grid = SO3Grid(32)
    idx = 7

    mat_idx = resolve_rotation_matrix(idx, so3_grid=grid)
    mat_rot = resolve_rotation_matrix(grid.rotors[idx])

    np.testing.assert_allclose(mat_idx, mat_rot)


def test_so3_grid_haar_mode_reproducible_with_seed():
    from moz.grid import sample_rotors_so3_random

    r1 = sample_rotors_so3_random(16, seed=123)
    r2 = sample_rotors_so3_random(16, seed=123)

    np.testing.assert_allclose(rotors_to_array(r1), rotors_to_array(r2))


def test_so3_grid_unknown_sampling_mode_raises():
    with pytest.raises(ValueError, match="sampling_mode"):
        SO3Grid(8, sampling_mode="bad-mode")
