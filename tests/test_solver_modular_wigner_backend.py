import numpy as np
import pytest

pytest.importorskip("quaternionic")
pytest.importorskip("spherical")

from moz.angular_wigner import get_wigner_operator
from moz.coeff_fft import coeffs_to_samples
from moz.grid import SO3Grid
from moz.solver_modular import MOZSolver


def _build_small_u_samples(rotors, lmax, nx, ny, nz):
    a_matrix, _, _, _ = get_wigner_operator(rotors, lmax, cache=False)
    x = np.arange(nx).reshape(nx, 1, 1)
    y = np.arange(ny).reshape(1, ny, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    base = 1.0e-3 * (x - 2.0 * y + 3.0 * z)
    coeffs = np.broadcast_to(base[..., None], base.shape + (a_matrix.shape[1],)).copy()
    return coeffs_to_samples(coeffs, a_matrix).real


def test_wigner_backend_shapes_and_history():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)
    u_cart = np.moveaxis(u_samples, -1, 0)

    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=lmax,
        mixing=0.3,
        max_iter=50,
        tol=1.0e-8,
        wigner_cache=False,
    )
    h, c, _ = solver.solve(max_iter=50, tol=1.0e-8, verbose=False)

    assert h.shape == u_cart.shape
    assert c.shape == u_cart.shape
    assert solver.wigner_history is not None
    assert solver.wigner_history["n_iter"] >= 1
    assert np.isfinite(solver.wigner_history["rel"][-1])


def test_wigner_backend_deterministic():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)
    u_cart = np.moveaxis(u_samples, -1, 0)

    solver1 = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=lmax,
        mixing=0.3,
        max_iter=50,
        tol=1.0e-8,
        wigner_cache=False,
    )
    h1, c1, _ = solver1.solve(max_iter=50, tol=1.0e-8, verbose=False)

    solver2 = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=lmax,
        mixing=0.3,
        max_iter=50,
        tol=1.0e-8,
        wigner_cache=False,
    )
    h2, c2, _ = solver2.solve(max_iter=50, tol=1.0e-8, verbose=False)

    np.testing.assert_allclose(h1, h2)
    np.testing.assert_allclose(c1, c2)


def test_wigner_backend_convergence_sanity():
    rotors = SO3Grid(64).rotors
    lmax = 2
    nx, ny, nz = 4, 3, 2
    u_samples = _build_small_u_samples(rotors, lmax, nx, ny, nz)
    u_cart = np.moveaxis(u_samples, -1, 0)

    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=lmax,
        mixing=0.3,
        max_iter=50,
        tol=1.0e-6,
        wigner_cache=False,
    )
    solver.solve(max_iter=50, tol=1.0e-6, verbose=False)

    history = solver.wigner_history
    assert history is not None
    assert history["converged"] or history["rel"][-1] < 1.0e-6


def test_legacy_backend_smoke():
    u_cart = np.zeros((2, 2, 2))
    solver = MOZSolver(u_cart, beta=1.0, rho=0.1, dx=1.0, dV=1.0)
    h, c, _ = solver.solve(max_iter=2, tol=1.0e-12, verbose=False)
    assert h.shape == u_cart.shape
    assert c.shape == u_cart.shape


def test_wigner_backend_validation_errors():
    u_cart = np.zeros((4, 2, 2, 2))
    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
    )
    h, c, _ = solver.solve(max_iter=2, tol=1.0e-6, verbose=False)
    assert h.shape == u_cart.shape
    assert c.shape == u_cart.shape

    rotors = SO3Grid(8).rotors
    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors[:-1],
    )
    with pytest.raises(ValueError):
        solver.solve(max_iter=1, tol=1.0e-6, verbose=False)


def test_wigner_backend_nonuniform_grid_smoke():
    rotors = SO3Grid(64).rotors
    lmax = 2
    coords = np.array(
        [
            [-0.5, -0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=float,
    )
    u_cart = np.zeros((rotors.shape[0], coords.shape[0]), dtype=float)

    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=np.ones(coords.shape[0]),
        grid_type="qc_grid",
        coords=coords,
        nufft_shape=(4, 4, 4),
        angular_backend="wigner",
        rotors=rotors,
        lmax=lmax,
        mixing=0.5,
        max_iter=10,
        tol=1.0e-10,
        wigner_cache=False,
    )

    h, c, _ = solver.solve(max_iter=10, tol=1.0e-10, verbose=False)

    assert h.shape == u_cart.shape
    assert c.shape == u_cart.shape
    assert solver.wigner_history is not None


def test_wigner_falls_back_for_single_orientation(capsys):
    u_cart = np.zeros((1, 2, 2, 2))
    solver_samples = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="samples",
    )
    solver_samples.solve(max_iter=2, tol=1.0e-12, verbose=True, print_every=1)
    samples_out = capsys.readouterr().out

    rotors = SO3Grid(1).rotors
    solver_wigner = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.1,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=0,
    )
    solver_wigner.solve(max_iter=2, tol=1.0e-12, verbose=True, print_every=1)
    wigner_out = capsys.readouterr().out

    assert samples_out == wigner_out
    assert solver_wigner.wigner_history is None


def test_wigner_lmax_zero_matches_samples():
    rotors = SO3Grid(16).rotors
    nx, ny, nz = 4, 4, 3
    x = np.linspace(-1.0, 1.0, nx).reshape(nx, 1, 1)
    y = np.linspace(-1.0, 1.0, ny).reshape(1, ny, 1)
    z = np.linspace(-1.0, 1.0, nz).reshape(1, 1, nz)
    base = 1.0e-4 * (x + y - z)
    u_samples = np.broadcast_to(base[..., None], base.shape + (rotors.shape[0],)).copy()
    u_cart = np.moveaxis(u_samples, -1, 0)

    solver_samples = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.05,
        dx=1.0,
        dV=1.0,
        angular_backend="samples",
        max_iter=50,
        tol=1.0e-8,
    )
    h_samples, c_samples, _ = solver_samples.solve(max_iter=50, tol=1.0e-8, verbose=False)

    solver_wigner = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.05,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=0,
        max_iter=50,
        tol=1.0e-8,
        wigner_cache=False,
    )
    h_wigner, c_wigner, _ = solver_wigner.solve(max_iter=50, tol=1.0e-8, verbose=False)

    np.testing.assert_allclose(h_samples, h_wigner)
    np.testing.assert_allclose(c_samples, c_wigner)


def test_wigner_isotropic_converges():
    rotors = SO3Grid(16).rotors
    nx, ny, nz = 4, 4, 3
    x = np.linspace(-1.0, 1.0, nx).reshape(nx, 1, 1)
    y = np.linspace(-1.0, 1.0, ny).reshape(1, ny, 1)
    z = np.linspace(-1.0, 1.0, nz).reshape(1, 1, nz)
    base = 1.0e-4 * (x + y + z)
    u_samples = np.broadcast_to(base[..., None], base.shape + (rotors.shape[0],)).copy()
    u_cart = np.moveaxis(u_samples, -1, 0)

    solver = MOZSolver(
        u_cart,
        beta=1.0,
        rho=0.05,
        dx=1.0,
        dV=1.0,
        angular_backend="wigner",
        rotors=rotors,
        lmax=2,
        max_iter=100,
        tol=1.0e-8,
        wigner_cache=False,
    )
    h, c, _ = solver.solve(max_iter=100, tol=1.0e-8, verbose=False)

    history = solver.wigner_history
    assert history is not None
    assert history["converged"] or history["rel"][-1] < 1.0e-8
    assert np.max(np.std(h, axis=0)) < 1.0e-8
    assert np.max(np.std(c, axis=0)) < 1.0e-8
    assert np.isrealobj(h)
    assert np.isrealobj(c)
