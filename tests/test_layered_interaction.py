import numpy as np

from moz.potential import compute_interaction_at_points


def test_interaction_scan_on_points_uses_monomer_subtraction():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])

    v_numbers = np.array([1])
    v_coords = np.array([[1.0, 0.0, 0.0]])

    translations = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    def fake_energy(numbers, positions):
        return float(np.sum(numbers) + np.sum(positions))

    energies = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        energy_fn=fake_energy,
    )

    # Interaction energy should be zero when the solvent is not translated
    # and should increase linearly with translation along x for the fake backend
    assert energies.shape == (2,)
    np.testing.assert_allclose(energies, np.array([0.0, 1.0]))


def test_interaction_scan_respects_multiple_orientations():
    u_numbers = np.array([1])
    u_coords = np.array([[0.0, 0.0, 0.0]])

    v_numbers = np.array([1])
    v_coords = np.array([[0.0, 1.0, 0.0]])

    translations = np.array([[0.0, 0.0, 0.0]])
    euler_angles = np.array([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0]])

    def fake_energy(numbers, positions):
        return float(np.sum(numbers) + np.sum(positions))

    energies = compute_interaction_at_points(
        u_numbers,
        u_coords,
        v_numbers,
        v_coords,
        translations,
        euler_angles=euler_angles,
        energy_fn=fake_energy,
    )

    assert energies.shape == (1, 2)
    # The fake backend includes the rotated coordinates in the energy sum
    np.testing.assert_allclose(energies, np.array([[0.0, -2.0]]))
