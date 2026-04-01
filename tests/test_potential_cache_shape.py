import numpy as np
import pytest

from moz.potential import _normalize_potential_orientation_axis


def test_normalize_potential_orientation_axis_keeps_orientation_first():
    u_vals = np.arange(12, dtype=float).reshape(3, 4)
    normalized = _normalize_potential_orientation_axis(u_vals, n_orientations=3)
    assert normalized.shape == (3, 4)
    np.testing.assert_allclose(normalized, u_vals)


def test_normalize_potential_orientation_axis_transposes_legacy_layout():
    u_vals = np.arange(12, dtype=float).reshape(4, 3)
    normalized = _normalize_potential_orientation_axis(u_vals, n_orientations=3)
    assert normalized.shape == (3, 4)
    np.testing.assert_allclose(normalized, u_vals.T)


def test_normalize_potential_orientation_axis_raises_on_ambiguous_shape():
    u_vals = np.zeros((4, 5), dtype=float)
    with pytest.raises(ValueError, match="Unable to infer orientation axis"):
        _normalize_potential_orientation_axis(u_vals, n_orientations=3)
