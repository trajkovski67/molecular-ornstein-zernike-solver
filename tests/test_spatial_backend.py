import numpy as np
import pytest

pytest.importorskip("finufft")

from moz.solver_modular import MOZSolver
from moz.spatial_backend import NUFFTSpatialBackend


def _make_uniform_coords(nx: int, ny: int, nz: int, spacing: float = 1.0) -> np.ndarray:
    x = (np.arange(nx) - (nx - 1) / 2.0) * spacing
    y = (np.arange(ny) - (ny - 1) / 2.0) * spacing
    z = (np.arange(nz) - (nz - 1) / 2.0) * spacing
    grid = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


def test_nufft_backend_roundtrip_uniform_grid():
    nx = ny = nz = 2
    coords = _make_uniform_coords(nx, ny, nz, spacing=1.0)
    weights = np.ones(coords.shape[0], dtype=float)

    solver = MOZSolver(
        np.zeros(coords.shape[0]),
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=weights,
        grid_type="qc_grid",
        coords=coords,
        nufft_shape=(8, 8, 8),
    )

    backend = NUFFTSpatialBackend(
        r_shape=(coords.shape[0],),
        k_shape=solver.kgrid_shape,
        forward_op=solver._nufft_forward,
        inverse_op=solver._nufft_inverse,
    )

    field_r = np.column_stack((np.ones(coords.shape[0]), 2.0 * np.ones(coords.shape[0])))
    field_k = backend.forward(field_r)

    k0 = tuple(dim // 2 for dim in solver.kgrid_shape)
    expected = np.sum(weights) * np.array([1.0, 2.0])
    np.testing.assert_allclose(field_k[k0], expected, atol=1e-6, rtol=1e-6)

    scaling = solver.k_dvol / (2.0 * np.pi) ** 3
    field_k_zero = np.zeros(field_k.shape, dtype=field_k.dtype)
    field_k_zero[k0] = np.array([1.0, 2.0]) / scaling
    field_rt = backend.inverse(field_k_zero)

    assert field_rt.shape == field_r.shape
    np.testing.assert_allclose(field_rt, field_r, atol=1e-6, rtol=1e-6)
