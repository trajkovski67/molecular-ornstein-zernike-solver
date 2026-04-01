"""Solve the MOZ equations on a layered Lebedev cavity using the NUFFT path.

This modular version breaks the workflow into logical pipeline functions for better
maintainability and reusability.
"""
from __future__ import annotations

import numpy as np
import sys
import threading
import select
from typing import Optional, Tuple, Dict, List, Union

from moz.config_cartesian_default import create_cartesian
from moz.config_lebedev_default import create_ar_ar_lebedev
from moz.config_qcgrid_default import create_qcgrid
from moz.config import (
    MOZConfig,
    create_euler_angles_from_config,
)
from moz.io import load_molecules
from moz.grid import SO3Grid, setup_grid, diagnose_grid
from moz.potential import compute_potential
from moz.solver_modular import MOZSolver, subtract_weighted_spatial_mean, subtract_uniform_mode
from moz.profiling import add_profiling_to_solver, get_profiler
from moz.print_utils import (
    print_section_header,
    print_memory_estimate,
    print_potential_diagnostics,
    print_solution_diagnostics,
    print_solver_status,
)
from moz.plot_utils import plot_radial_profiles, plot_3d_scatter
from moz.angular_wigner import get_wigner_operator
from moz.coeff_fft import samples_to_coeffs, coeffs_to_samples
from moz.pipeline_so3_oz import oz_solve_gamma_wigner
from moz.spatial_backend import NUFFTSpatialBackend, FFTSpatialBackend


def solve_with_density_ramp(
    solver: MOZSolver,
    target_rho: float,
    n_steps: int = 5,
    rho_start: Optional[float] = None,
    max_iter: int = 5000,
    tol: float = 1e-8,
    print_every: int = 100,
    callback: Optional[callable] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve MOZ with gradual density increase (continuation method).
    
    This "macroiteration" approach starts at low density where convergence
    is easier (gas-like limit) and gradually increases to the target density,
    using each solution as the initial guess for the next density step.
    
    Parameters
    ----------
    solver : MOZSolver
        Solver instance (rho will be modified in place)
    target_rho : float
        Target density to reach (bohr^-3)
    n_steps : int
        Number of density steps in the ramp
    rho_start : float, optional
        Starting density (default: target_rho / 10)
    max_iter : int
        Max iterations per density step
    tol : float
        Convergence tolerance
    print_every : int
        Print frequency within each density step
    callback : callable, optional
        User callback for each iteration
    verbose : bool
        Print progress
        
    Returns
    -------
    h, c, dG_solv : tuple
        Final solution at target density
    """
    if rho_start is None:
        rho_start = target_rho / 10.0
    
    rho_schedule = np.linspace(rho_start, target_rho, n_steps)
    
    if verbose:
        # Print solver header once at the beginning
        solver._print_header(max_iter, tol, print_every)
        
        print("\n" + "="*100)
        print("DENSITY RAMPING (CONTINUATION METHOD)")
        print("="*100)
        print(f"Starting density: {rho_start:.8f} bohr^-3")
        print(f"Target density:   {target_rho:.8f} bohr^-3")
        print(f"Number of steps:  {n_steps}")
        print(f"Density schedule:")
        for i, rho in enumerate(rho_schedule):
            print(f"  Step {i+1}/{n_steps}: ρ = {rho:.8f} bohr^-3")
        print("="*100)
    
    h_sol, c_sol, dG_sol = None, None, None
    
    for i, rho in enumerate(rho_schedule):
        if verbose:
            print("\n" + "=" * 100)
            print(f"MACROITERATION {i+1}/{n_steps}: ρ = {rho:.8f} bohr^-3 "
                  f"({100*rho/target_rho:.1f}% of target)")
            print("=" * 100)
        
        solver.rho = float(rho)
        
        gamma_init = None
        if h_sol is not None and c_sol is not None:
            gamma_init = h_sol - c_sol
            if verbose:
                print(f"Using previous solution as initial guess (warm start)")
        
        try:
            h_sol, c_sol, dG_sol = solver.solve(
                max_iter=max_iter,
                tol=tol,
                print_every=print_every,
                gamma_init=gamma_init,
                callback=callback,
                verbose=verbose,
                print_header=False,
            )
            
            if verbose:
                print(f"\n✓ Converged at ρ = {rho:.8f} bohr^-3")
                print(f"  ΔG_solv = {dG_sol:.6e} kcal/mol")
                print(f"  h range: [{np.min(h_sol):.6f}, {np.max(h_sol):.6f}]")
                print(f"  c range: [{np.min(c_sol):.6f}, {np.max(c_sol):.6f}]")
        
        except RuntimeError as e:
            if verbose:
                print(f"\n✗ Failed to converge at ρ = {rho:.8f} bohr^-3")
                print(f"  Error: {e}")
            
            if i == 0:
                raise RuntimeError(
                    f"Density ramp failed at first step (ρ = {rho:.8f}). "
                    "Try reducing rho_start or increasing mixing parameter."
                ) from e
            
            if verbose:
                print(f"  Returning solution from previous step (ρ = {rho_schedule[i-1]:.8f} bohr^-3)")
            break
    
    if verbose:
        print("\n" + "="*100)
        print("DENSITY RAMP COMPLETED")
        print("="*100)
        print(f"Final density: {solver.rho:.8f} bohr^-3")
        if h_sol is not None:
            print(f"Final ΔG_solv: {dG_sol:.6e} kcal/mol")
        print("="*100)
    
    return h_sol, c_sol, dG_sol


def solve_with_temperature_ramp(
    solver: MOZSolver,
    target_temp: float,
    n_steps: int = 5,
    temp_start: float = 300.0,
    max_iter: int = 5000,
    tol: float = 1e-8,
    print_every: int = 100,
    callback: Optional[callable] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve MOZ with gradual temperature decrease (continuation method).
    
    This approach starts at high temperature (300K by default) where convergence
    is easier (more disordered, gas-like) and gradually decreases to the target
    temperature, using each solution as the initial guess for the next step.
    
    Parameters
    ----------
    solver : MOZSolver
        Solver instance (temperature and beta will be modified in place)
    target_temp : float
        Target temperature to reach (K)
    n_steps : int
        Number of temperature steps in the ramp
    temp_start : float
        Starting temperature (default: 300K)
    max_iter : int
        Max iterations per temperature step
    tol : float
        Convergence tolerance
    print_every : int
        Print frequency within each temperature step
    callback : callable, optional
        User callback for each iteration
    verbose : bool
        Print progress
        
    Returns
    -------
    h, c, dG_solv : tuple
        Final solution at target temperature
    """
    # Create temperature schedule (decreasing from start to target)
    temp_schedule = np.linspace(temp_start, target_temp, n_steps)
    
    if verbose:
        # Print solver header once at the beginning
        solver._print_header(max_iter, tol, print_every)
        
        print("\n" + "="*100)
        print("TEMPERATURE RAMPING (CONTINUATION METHOD)")
        print("="*100)
        print(f"Starting temperature: {temp_start:.2f} K")
        print(f"Target temperature:   {target_temp:.2f} K")
        print(f"Number of steps:      {n_steps}")
        print(f"Temperature schedule:")
        for i, temp in enumerate(temp_schedule):
            print(f"  Step {i+1}/{n_steps}: T = {temp:.2f} K (β = {1.0/(temp * 3.1668105e-6):.2f} Hartree^-1)")
        print("="*100)
    
    h_sol, c_sol, dG_sol = None, None, None
    
    for i, temp in enumerate(temp_schedule):
        # Update temperature and beta (k_B = 3.1668105e-6 Hartree/K)
        beta = 1.0 / (temp * 3.1668105e-6)
        
        if verbose:
            print("\n" + "=" * 100)
            print(f"MACROITERATION {i+1}/{n_steps}: T = {temp:.2f} K, β = {beta:.2f} Hartree^-1")
            print("=" * 100)
        
        solver.temperature_K = float(temp)
        solver.beta = float(beta)
        
        gamma_init = None
        if h_sol is not None and c_sol is not None:
            gamma_init = h_sol - c_sol
            if verbose:
                print(f"Using previous solution as initial guess (warm start)")
        
        try:
            h_sol, c_sol, dG_sol = solver.solve(
                max_iter=max_iter,
                tol=tol,
                print_every=print_every,
                gamma_init=gamma_init,
                callback=callback,
                verbose=verbose,
                print_header=False,
            )
            
            if verbose:
                print(f"\n✓ Converged at T = {temp:.2f} K")
                print(f"  ΔG_solv = {dG_sol:.6e} kcal/mol")
                print(f"  h range: [{np.min(h_sol):.6f}, {np.max(h_sol):.6f}]")
                print(f"  c range: [{np.min(c_sol):.6f}, {np.max(c_sol):.6f}]")
        
        except RuntimeError as e:
            if verbose:
                print(f"\n✗ Failed to converge at T = {temp:.2f} K")
                print(f"  Error: {e}")
            
            if i == 0:
                raise RuntimeError(
                    f"Temperature ramp failed at first step (T = {temp:.2f} K). "
                    "Try increasing temp_start or adjusting mixing parameter."
                ) from e
            
            if verbose:
                print(f"  Returning solution from previous step (T = {temp_schedule[i-1]:.2f} K)")
            break
    
    if verbose:
        print("\n" + "="*100)
        print("TEMPERATURE RAMP COMPLETED")
        print("="*100)
        print(f"Final temperature: {solver.temperature_K:.2f} K")
        print(f"Final beta: {solver.beta:.2f} Hartree^-1")
        if h_sol is not None:
            print(f"Final ΔG_solv: {dG_sol:.6e} kcal/mol")
        print("="*100)
    
    return h_sol, c_sol, dG_sol


# ==============================================================================
# PIPELINE FUNCTIONS
# ==============================================================================

def setup_rotation(
    config: MOZConfig,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[SO3Grid]]:
    """Configure orientational sampling.

    Returns
    -------
    tuple
        (euler_angles, euler_angles_deg, so3_grid)
    """
    print_section_header("CONFIGURE ORIENTATIONAL SAMPLING")

    so3_grid = None
    if not config.rotation.enabled:
        euler_angles = np.array([[0.0, 0.0, 0.0]])
        euler_angles_deg = np.degrees(euler_angles)
    elif config.rotation.orientation_mode == "euler":
        euler_angles = create_euler_angles_from_config(config)
        euler_angles_deg = np.degrees(euler_angles)
    else:
        euler_angles = None
        euler_angles_deg = None
        so3_grid = SO3Grid(
            config.rotation.n_orientations,
            sampling_mode=config.rotation.sampling_mode,
        )

    print(f"Rotational sampling: {'Enabled' if config.rotation.enabled else 'Disabled'}")
    print(f"Orientation mode: {config.rotation.orientation_mode}")
    print(f"Number of orientations: {config.rotation.n_orientations}")
    if config.rotation.enabled and config.rotation.orientation_mode == "euler":
        print(f"  Theta samples (polar): {config.rotation.n_theta}")
        print(f"  Phi samples (azimuthal): {config.rotation.n_phi}")
        print(f"  Gamma samples: {config.rotation.n_gamma}")
        print(f"Euler angles shape: {euler_angles.shape}")
    elif config.rotation.enabled:
        print("  Quaternionic sampling: SO(3) rotor grid")
        print(f"  SO(3) sampling mode: {config.rotation.sampling_mode}")

    return euler_angles, euler_angles_deg, so3_grid


def estimate_memory(coords: np.ndarray, config: MOZConfig) -> None:
    """Estimate memory requirements."""
    print_section_header("ESTIMATE MEMORY REQUIREMENTS")
    
    n_grid_points = coords.shape[0]
    n_orientations = config.rotation.n_orientations
    
    print_memory_estimate(n_grid_points, n_orientations)


def diagnose_potential(u_grid: np.ndarray, layers_xyz: list = None,
                      verbose: bool = True) -> None:
    """Print potential diagnostics."""
    if not verbose:
        return
    
    print_section_header("POTENTIAL DIAGNOSTICS")
    print_potential_diagnostics(u_grid, layers_xyz)


def create_solver(u_grid: np.ndarray, config: MOZConfig,
                 coords: np.ndarray, dV: np.ndarray,
                 dx: Optional[float] = None,
                 nufft_shape: Tuple[int, int, int] = (128, 128, 128),
                 rotors: Optional[np.ndarray] = None,
                 lmax: int = 2,
                 w_orient: Optional[np.ndarray] = None,
                 svd_tol: float = 1e-10,
                 lam: float = 0.0,
                 oz_mode: str = "diagonal",
                 mixing_method: str = "picard",
                 m_hist: int = 5,
                 ridge: float = 1e-12,
                 wigner_cache: bool = True,
                 wigner_grid_id: Optional[Union[int, str]] = None) -> MOZSolver:
    """Initialize MOZ solver.
    
    Returns
    -------
    MOZSolver
        Configured solver instance
    """
    print_section_header("INITIALIZE MOZ SOLVER")
    if config.grid.grid_type in {"cartesian", "fft_cartesian"}:
        print("FFT grid: using Cartesian FFT backend")
    else:
        print(f"NUFFT modes: {nufft_shape}")
    print(f"  Closure: {config.solver.closure}")
    print(f"  Strategy: {config.solver.strategy}")
    print(f"  Density: {config.thermo.density} bohr^-3")
    print(f"  Temperature: {config.thermo.temperature} K")
    print(f"  Beta: {config.thermo.beta:.2f} Hartree^-1")
    # config.solver.gmres_maxiter = 20
    
    strategy = config.solver.strategy
    
    u_cart = u_grid
    solver_coords = coords
    solver_nufft_shape = nufft_shape
    solver_dx = dx
    if config.grid.grid_type in {"cartesian", "fft_cartesian"}:
        n_points = config.grid.n_points
        n_grid_total = n_points ** 3
        n_orientations = config.rotation.n_orientations if config.rotation.enabled else 1
        if u_cart.ndim == 1:
            u_cart = u_cart.reshape((n_points, n_points, n_points))
        elif u_cart.ndim == 2:
            if (
                config.rotation.enabled
                and u_cart.shape[0] == n_grid_total
                and u_cart.shape[1] == n_orientations
            ):
                print(
                    "  Detected legacy cached potential layout (n_points, n_orient); "
                    "transposing to (n_orient, n_points)."
                )
                u_cart = np.moveaxis(u_cart, -1, 0)
            u_cart = u_cart.reshape((u_cart.shape[0], n_points, n_points, n_points))
        else:
            raise ValueError(
                f"Cartesian grids require 1D or 2D u_grid before reshaping, got {u_cart.shape}"
            )
        solver_coords = None
        solver_nufft_shape = None
        if solver_dx is None:
            raise ValueError("dx must be provided for Cartesian grid solvers")
    closure_kwargs = {}
    if isinstance(config.solver.closure, str) and config.solver.closure.upper() in {"RY", "ROGERS-YOUNG"}:
        if config.grid.grid_type in {"cartesian", "fft_cartesian"}:
            r_max = config.grid.r_max
            n_points = config.grid.n_points
            endpoint = config.grid.grid_type == "cartesian"
            x = np.linspace(-r_max, r_max, n_points, endpoint=endpoint)
            X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
            r = np.sqrt(X**2 + Y**2 + Z**2)
        else:
            r = np.linalg.norm(coords, axis=1)
        closure_kwargs["r"] = r

    solver = MOZSolver(
        u_cart=u_cart,
        beta=config.thermo.beta,
        temperature_K=config.thermo.temperature,
        rho=config.thermo.density,
        dx=solver_dx,
        dV=dV,
        grid_type=config.grid.grid_type,
        coords=solver_coords,
        nufft_shape=solver_nufft_shape,
        nufft_eps=1e-12,
        angular_backend=config.solver.angular_backend,
        rotors=rotors,
        lmax=lmax,
        w_orient=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        oz_mode=oz_mode,
        closure=config.solver.closure,
        closure_name=config.solver.closure_name,
        strategy=strategy,
        depth=config.solver.depth,
        mixing=config.solver.mixing,
        mixing_method=mixing_method,
        m_hist=m_hist,
        ridge=ridge,
        bootstrap_mixing=config.solver.bootstrap_mixing,
        py_compressibility=config.solver.py_compressibility,
        gmres_alpha=config.solver.gmres_alpha,
        gmres_tol=config.solver.gmres_tol,
        gmres_maxiter=config.solver.gmres_maxiter,
        gmres_restart=config.solver.gmres_restart,
        use_preconditioner=config.solver.use_preconditioner,
        lgmres_inner_m=config.solver.lgmres_inner_m,
        lgmres_outer_k=config.solver.lgmres_outer_k,
        composite_simple_mixing=config.solver.composite_simple_mixing,
        composite_diis_mixing=config.solver.composite_diis_mixing,
        composite_simple_tol=config.solver.composite_simple_tol,
        composite_diis_tol=config.solver.composite_diis_tol,
        composite_newton_strategy=config.solver.composite_newton_strategy,
        wigner_cache=wigner_cache,
        wigner_grid_id=wigner_grid_id,
        **closure_kwargs,
    )
    
    # Load checkpoint if available and requested
    if config.output.use_initial_guess:
        print("\nAttempting to load checkpoint from previous run...")
        from moz.io import load_lebedev_checkpoint
        
        h_init = load_lebedev_checkpoint(config)
        
        if h_init is not None:
            if h_init.shape == solver.h.shape:
                solver.h = h_init.copy()
                # Derive c from h using closure relation
                solver.c = solver.closure.apply(solver.h - solver.c)
                print("  Successfully loaded and applied checkpoint as initial guess\\n")
            else:
                print(f"  Checkpoint shape mismatch: {h_init.shape} vs {solver.h.shape}, ignoring\\n")
        else:
            print("  No compatible checkpoint found\\n")
    
    return solver


def solve_moz(solver: MOZSolver, config: MOZConfig,
             use_density_ramp: bool = True,
             use_temperature_ramp: bool = False,
             ramp_steps: int = 5,
             ramp_start: Optional[float] = None,
             temp_ramp_steps: int = 5,
             temp_start: float = 300.0,
             extra_callback: Optional[callable] = None) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve MOZ equations.
    
    Parameters
    ----------
    solver : MOZSolver
        Solver instance
    config : MOZConfig
        Configuration
    use_density_ramp : bool
        Enable density ramping
    use_temperature_ramp : bool
        Enable temperature ramping
    ramp_steps : int
        Number of density ramp steps
    ramp_start : float, optional
        Starting density for ramp
    temp_ramp_steps : int
        Number of temperature ramp steps
    temp_start : float
        Starting temperature for ramp (K)
    
    Returns
    -------
    tuple
        (h_sol, c_sol, dG_solv)
    """
    print_section_header("SOLVE MOZ EQUATIONS")
    
    print(f"  Max iterations: {config.solver.max_iter}")
    print(f"  Tolerance: {config.solver.tolerance:.2e}")
    print(f"  Mixing: {config.solver.mixing}")
    if use_density_ramp:
        rho_start_display = ramp_start if ramp_start else config.thermo.density / 10.0
        print(f"  Density ramping: ENABLED ({ramp_steps} steps from "
              f"{rho_start_display:.8f} to {config.thermo.density:.8f})")
    else:
        print(f"  Density ramping: DISABLED")
    
    if use_temperature_ramp:
        print(f"  Temperature ramping: ENABLED ({temp_ramp_steps} steps from "
              f"{temp_start:.2f}K to {config.thermo.temperature:.2f}K)")
    else:
        print(f"  Temperature ramping: DISABLED")
    
    add_profiling_to_solver(solver)
    
    stop_flag = {'flag': False}
    
    # Setup ESC key listener
    def keyboard_listener():
        """Background thread to monitor ESC key press."""
        print("  Press ESC to stop solver and continue to post-processing...")
        while not stop_flag['flag']:
            if sys.stdin.isatty():
                # Unix/Linux: Use select to check for input
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    key = sys.stdin.read(1)
                    if key == '\x1b':  # ESC key
                        print("\n⏸ ESC pressed - stopping solver...")
                        stop_flag['flag'] = True
                        break
            else:
                # Fallback if not in a TTY
                break
    
    # Start keyboard monitoring thread
    listener_thread = threading.Thread(target=keyboard_listener, daemon=True)
    listener_thread.start()
    
    # Setup checkpoint callback if enabled
    checkpoint_callback = None
    if config.output.save_state_every > 0:
        from moz.io import save_lebedev_checkpoint, generate_lebedev_checkpoint_filename
        
        print(f"  Checkpoint saving: every {config.output.save_state_every} iterations")
        
        def checkpoint_callback(iteration: int, h: np.ndarray, c: np.ndarray, residual: float) -> None:
            if iteration % config.output.save_state_every == 0:
                print(f"  [DEBUG callback: h.shape={h.shape}, dtype={h.dtype}, size={h.nbytes / (1024*1024):.2f} MB]")
                checkpoint_file = generate_lebedev_checkpoint_filename(config, iteration)
                save_lebedev_checkpoint(checkpoint_file, h, config)
    
    def monitor(iteration: int, h: np.ndarray, c: np.ndarray, residual: float) -> None:
        # Check for numerical issues
        if not np.isfinite(residual):
            raise RuntimeError(f"Non-finite residual at iteration {iteration}")
        if stop_flag['flag']:
            raise RuntimeError(f"User stop at iteration {iteration}")
        
        # Call checkpoint callback if enabled
        if checkpoint_callback is not None:
            checkpoint_callback(iteration, h, c, residual)
        if extra_callback is not None:
            extra_callback(iteration, h, c, residual)
    
    converged = False
    try:
        # Apply temperature ramping first if enabled
        if use_temperature_ramp:
            h_sol, c_sol, dG_solv = solve_with_temperature_ramp(
                solver=solver,
                target_temp=config.thermo.temperature,
                n_steps=temp_ramp_steps,
                temp_start=temp_start,
                max_iter=config.solver.max_iter,
                tol=config.solver.tolerance,
                print_every=max(1, config.solver.print_every),
                callback=monitor,
                verbose=True,
            )
        # Then apply density ramping if enabled
        elif use_density_ramp:
            h_sol, c_sol, dG_solv = solve_with_density_ramp(
                solver=solver,
                target_rho=config.thermo.density,
                n_steps=ramp_steps,
                rho_start=ramp_start,
                max_iter=config.solver.max_iter,
                tol=config.solver.tolerance,
                print_every=max(1, config.solver.print_every),
                callback=monitor,
                verbose=True,
            )
        else:
            h_sol, c_sol, dG_solv = solver.solve(
                max_iter=config.solver.max_iter,
                tol=config.solver.tolerance,
                print_every=max(1, config.solver.print_every),
                callback=monitor,
            )
        converged = True
    
    except RuntimeError as e:
        error_msg = str(e)
        if "User stop" in error_msg:
            print(f"\n⏸ Solver stopped by user")
        else:
            print(f"\n✗ Solver failed to converge: {e}")
        
        h_sol = solver.h
        c_sol = solver.c
        dG_solv = solver.dG_solv
        
        print(f"\nLast iteration diagnostics:")
        print(f"  h(r) range: [{np.min(h_sol):.6e}, {np.max(h_sol):.6e}]")
        print(f"  c(r) range: [{np.min(c_sol):.6e}, {np.max(c_sol):.6e}]")
        print(f"  Non-finite h: {np.sum(~np.isfinite(h_sol))}")
        print(f"  Non-finite c: {np.sum(~np.isfinite(c_sol))}")
    
    finally:
        stop_flag['flag'] = True
    
    print_solver_status(converged, h_sol, c_sol, dG_solv)
    get_profiler().report()
    
    return h_sol, c_sol, dG_solv


def _prepare_radial_binner(coords: np.ndarray,
                           max_points: int = 20000,
                           n_bins: int = 200,
                           r_max: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.linalg.norm(coords, axis=1)
    if r_max is None:
        r_max = float(np.max(r))
    if coords.shape[0] > max_points:
        step = int(np.ceil(coords.shape[0] / max_points))
        idx = np.arange(0, coords.shape[0], step, dtype=int)
    else:
        idx = np.arange(coords.shape[0], dtype=int)
    r_sub = r[idx]
    edges = np.linspace(0.0, r_max, n_bins + 1)
    bin_ids = np.searchsorted(edges, r_sub, side='right') - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    return idx, edges, bin_ids


def _radial_mean(values: np.ndarray,
                 idx: np.ndarray,
                 bin_ids: np.ndarray,
                 n_bins: int) -> np.ndarray:
    v = values.reshape(-1)[idx]
    sums = np.bincount(bin_ids, weights=v, minlength=n_bins)
    counts = np.bincount(bin_ids, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(counts > 0, sums / counts, 0.0)
    return out


def _write_radial_animation(frames: Dict[str, List[np.ndarray]],
                            r_centers: np.ndarray,
                            output_path: str,
                            fps: int = 5) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, FFMpegWriter
    except Exception as exc:
        print(f"  Animation skipped: {exc}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(6, 5))
    (ax_h, ax_c), (ax_g, ax_gamma) = axes

    line_h, = ax_h.plot([], [], "b-", linewidth=0.8)
    line_c, = ax_c.plot([], [], "r-", linewidth=0.8)
    line_g, = ax_g.plot([], [], "g-", linewidth=0.8)
    line_gamma, = ax_gamma.plot([], [], "m-", linewidth=0.8)

    ax_h.set_title("h(r)")
    ax_c.set_title("c(r)")
    ax_g.set_title("g(r)")
    ax_gamma.set_title("γ(r)")
    for ax in axes.flat:
        ax.set_xlim(float(r_centers[0]), float(r_centers[-1]))
        ax.grid(True, alpha=0.3)

    def _limits(series: List[np.ndarray]) -> Tuple[float, float]:
        arr = np.concatenate(series) if series else np.array([0.0])
        ymin = float(np.min(arr))
        ymax = float(np.max(arr))
        if ymin == ymax:
            ymin -= 1.0
            ymax += 1.0
        return ymin, ymax

    ax_h.set_ylim(*_limits(frames["h"]))
    ax_c.set_ylim(*_limits(frames["c"]))
    ax_g.set_ylim(*_limits(frames["g"]))
    ax_gamma.set_ylim(*_limits(frames["gamma"]))

    def update(i: int):
        line_h.set_data(r_centers, frames["h"][i])
        line_c.set_data(r_centers, frames["c"][i])
        line_g.set_data(r_centers, frames["g"][i])
        line_gamma.set_data(r_centers, frames["gamma"][i])
        return line_h, line_c, line_g, line_gamma

    anim = FuncAnimation(fig, update, frames=len(frames["h"]), interval=200, blit=True)
    try:
        anim.save(output_path, writer=FFMpegWriter(fps=fps))
        print(f"  Saved animation to {output_path}")
    except Exception as exc:
        print(f"  Animation save failed: {exc}")
    finally:
        plt.close(fig)


def analyze_solution(h_sol: np.ndarray, c_sol: np.ndarray,
                    coords: np.ndarray, config: MOZConfig,
                    verbose: bool = True) -> None:
    """Post-processing and solution diagnostics."""
    if not verbose:
        return
    
    print_section_header("POST-PROCESSING & SOLUTION DIAGNOSTICS")
    print_solution_diagnostics(h_sol, c_sol)


def visualize(coords: np.ndarray, h_sol: np.ndarray, c_sol: np.ndarray,
             config: MOZConfig, show_plots: bool = False) -> None:
    """Create visualization plots."""
    if not config.output.save_plots:
        return
    
    print_section_header("VISUALIZATION")
    
    try:
        plot_radial_profiles(
            coords,
            h_sol,
            c_sol,
            output_dir=config.output.output_dir,
            show=show_plots,
            rotation_sampling_enabled=config.rotation.enabled,
        )
        
        plot_3d_scatter(coords, h_sol, title="h(r)", 
                      output_dir=config.output.output_dir,
                      filename="h_3d_scatter.png", show=show_plots)
        
    except ImportError as e:
        print(f"  Visualization skipped: {e}")
    except Exception as e:
        print(f"  Visualization error: {e}")


# ==============================================================================
# WIGNER OPERATOR DIAGNOSTICS
# ==============================================================================

def diagnose_wigner_operator_normalization(rotors: np.ndarray, lmax: int,
                                          w_orient: Optional[np.ndarray] = None,
                                          svd_tol: float = 1e-10,
                                          lam: float = 0.0,
                                          cache: bool = True,
                                          grid_id: Optional[Union[int, str]] = None) -> None:
    """Print normalization diagnostics for Wigner design matrix A and pseudoinverse P."""
    print_section_header("WIGNER A/P NORMALIZATION DIAGNOSTICS")

    A, P, lmns, _ = get_wigner_operator(
        rotors,
        lmax,
        w=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        cache=cache,
        grid_id=grid_id,
    )

    n_orient, n_coeff = A.shape
    print(f"A shape: {A.shape}, P shape: {P.shape}, n_coeff(lmax={lmax}): {n_coeff}")

    PA = P @ A
    I_coeff = np.eye(n_coeff, dtype=PA.dtype)
    pa_err = np.linalg.norm(PA - I_coeff, ord=np.inf)

    AP = A @ P
    ap_idem_err = np.linalg.norm(AP @ AP - AP, ord=np.inf)

    svals = np.linalg.svd(A, compute_uv=False)
    cond_A = float(svals[0] / svals[-1]) if svals.size and svals[-1] > 0 else np.inf

    a_col_norms = np.linalg.norm(A, axis=0)
    p_row_norms = np.linalg.norm(P, axis=1)

    print(f"||P@A - I||_inf: {pa_err:.6e}")
    print(f"||A@P@A@P - A@P||_inf (projector idempotency): {ap_idem_err:.6e}")
    print(f"cond(A): {cond_A:.6e}")
    print(f"A column norms: min={np.min(a_col_norms):.6e}, max={np.max(a_col_norms):.6e}")
    print(f"P row norms:    min={np.min(p_row_norms):.6e}, max={np.max(p_row_norms):.6e}")

    if n_coeff == 1:
        print("lmax=0 implies exactly one Wigner coefficient channel.")


def diagnose_wigner_lmax0_equivalence(solver: MOZSolver,
                                     rotors: np.ndarray,
                                     lmax: int,
                                     w_orient: Optional[np.ndarray] = None,
                                     svd_tol: float = 1e-10,
                                     lam: float = 0.0,
                                     cache: bool = True,
                                     grid_id: Optional[Union[int, str]] = None) -> None:
    """Run quick parity checks for isotropic behavior at lmax=0."""
    print_section_header("WIGNER LMAX=0 PARITY CHECKS")

    if lmax != 0:
        print(f"Skipping parity checks because lmax={lmax} (expected 0 for this diagnostic).")
        return
    if solver.u.ndim < 2:
        print("Skipping parity checks because solver.u is not orientation-resolved.")
        return

    # (1) Potential isotropy check across orientations.
    u0 = solver.u[0]
    max_u_spread = 0.0
    for i in range(1, solver.u.shape[0]):
        max_u_spread = max(max_u_spread, float(np.max(np.abs(solver.u[i] - u0))))
    print(f"max_omega ||u[omega]-u[0]||_inf: {max_u_spread:.6e}")

    gamma0 = np.zeros_like(solver.u)

    # (2) Closure isotropy check from gamma=0.
    c0 = solver.closure.apply(gamma0)
    c0 = subtract_weighted_spatial_mean(c0, solver.dV_weights, orient_axis=0)
    max_c_spread = 0.0
    for i in range(1, c0.shape[0]):
        max_c_spread = max(max_c_spread, float(np.max(np.abs(c0[i] - c0[0]))))
    print(f"max_omega ||c(0)[omega]-c(0)[0]||_inf: {max_c_spread:.6e}")

    # (3) A/P projection identity on current c-field.
    A, P, _, _ = get_wigner_operator(
        rotors,
        lmax,
        w=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        cache=cache,
        grid_id=grid_id,
    )
    print("A matrix:")
    print(np.array2string(A, precision=6, suppress_small=False))
    print("P matrix:")
    print(np.array2string(P, precision=6, suppress_small=False))
    c_last = np.moveaxis(c0, 0, -1)
    C = samples_to_coeffs(c_last, P)
    c_hat_last = coeffs_to_samples(C, A)
    c_hat = np.moveaxis(c_hat_last, -1, 0)
    c_proj_err = float(np.max(np.abs(c_hat - c0)))
    print(f"||S(A(P(c))) - c||_inf at gamma=0: {c_proj_err:.6e}")

    # (4) One-step OZ parity: Wigner lmax=0 vs scalar sample-space update.
    if solver.grid_type in {"layered_cavity", "qc_grid"}:
        parity_spatial_backend = NUFFTSpatialBackend(
            r_shape=(solver.coords_phys.shape[0],),
            k_shape=solver.kgrid_shape,
            forward_op=solver._nufft_forward,
            inverse_op=solver._nufft_inverse,
        )
    else:
        parity_spatial_backend = FFTSpatialBackend(
            r_shape=gamma0.shape[1:] if gamma0.ndim > 1 else gamma0.shape,
            fft_axes=tuple(range(gamma0.ndim - 1)) if gamma0.ndim > 1 else (0,),
        )

    c_wigner = solver.closure.apply(gamma0)
    c_wigner = subtract_uniform_mode(c_wigner, solver.dV_weights, orient_axis=0, mode="per_orientation")
    gamma_wigner = oz_solve_gamma_wigner(
        gamma0,
        solver.closure,
        rotors,
        lmax=lmax,
        rho=solver.rho,
        c_samples_input=c_wigner,
        w_orient=w_orient,
        svd_tol=svd_tol,
        lam=lam,
        oz_mode=solver.oz_mode,
        orient_axis=0,
        spatial_backend=parity_spatial_backend,
        cache=cache,
        grid_id=grid_id,
        return_intermediates=True,
    )
    gamma_wigner, gamma_intermediates = gamma_wigner

    gamma_coeff_diag = gamma_intermediates.get("gamma_coeffs")
    gamma_k_diag = gamma_intermediates.get("Gamma_k")
    if gamma_coeff_diag is None or gamma_k_diag is None:
        c_samples_last = np.moveaxis(np.asarray(c_wigner), 0, -1)
        c_coeff = samples_to_coeffs(c_samples_last, P)
        c_k_coeff = parity_spatial_backend.forward(c_coeff)
        denom = 1.0 - solver.rho * c_k_coeff
        denom_safe = np.where(np.abs(denom) < 1e-14, 1e-14, denom)
        gamma_k_diag = solver.rho * c_k_coeff * c_k_coeff / denom_safe
        gamma_coeff_diag = parity_spatial_backend.inverse(gamma_k_diag)

    run_inverse_consistency_tests(
        gamma_trial_wigner=gamma_wigner,
        Gamma_coeff_r=np.asarray(gamma_coeff_diag),
        nufft_forward=parity_spatial_backend.forward,
        P=P,
        Gamma_k_coeff=np.asarray(gamma_k_diag),
        label="lmax=0 parity one-step",
    )
    if w_orient is None:
        c_scalar = np.mean(c0, axis=0)
    else:
        w_norm = np.asarray(w_orient, dtype=float)
        w_norm = w_norm / np.sum(w_norm)
        c_scalar = np.tensordot(w_norm, c0, axes=(0, 0))
    if solver.grid_type in {"layered_cavity", "qc_grid"}:
        c_k = solver._nufft_forward(c_scalar)
        gamma_k = solver.rho * c_k * c_k / (1.0 - solver.rho * c_k)
        gamma_scalar = solver._nufft_inverse(gamma_k)
    else:
        c_k = solver._fft_3d(c_scalar)
        gamma_k = solver.rho * c_k * c_k / (1.0 - solver.rho * c_k)
        gamma_scalar = solver._ifft_3d(gamma_k)

    max_gamma_parity = float(np.max(np.abs(gamma_wigner - gamma_scalar[None, ...])))
    print(f"max_omega ||gamma_wigner[omega]-gamma_scalar||_inf (one-step): {max_gamma_parity:.6e}")


def max_diff(x: np.ndarray, y: np.ndarray) -> float:
    """Return max absolute difference between arrays with identical shape."""
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"shape mismatch in max_diff: {x_arr.shape} vs {y_arr.shape}")
    return float(np.max(np.abs(x_arr - y_arr)))


def rms_diff(x: np.ndarray, y: np.ndarray) -> float:
    """Return RMS absolute difference between arrays with identical shape."""
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"shape mismatch in rms_diff: {x_arr.shape} vs {y_arr.shape}")
    d = x_arr - y_arr
    return float(np.sqrt(np.mean(np.abs(d) ** 2)))


def run_inverse_consistency_tests(
    gamma_trial_wigner: np.ndarray,
    Gamma_coeff_r: np.ndarray,
    nufft_forward,
    P: np.ndarray,
    Gamma_k_coeff: Optional[np.ndarray] = None,
    *,
    label: str = "step-4",
    warn_tol: float = 1e-10,
) -> None:
    """Log inverse/synthesis consistency diagnostics for scientific debugging."""
    gamma_trial_wigner = np.asarray(gamma_trial_wigner)
    Gamma_coeff_r = np.asarray(Gamma_coeff_r)
    P = np.asarray(P)

    gamma_trial_last = np.moveaxis(gamma_trial_wigner, 0, -1)
    coeff_from_trial = np.tensordot(gamma_trial_last, P.T, axes=([-1], [0]))

    gamma_coeff_ref = Gamma_coeff_r
    if coeff_from_trial.shape != gamma_coeff_ref.shape:
        if coeff_from_trial.shape == np.asarray(gamma_coeff_ref).T.shape:
            gamma_coeff_ref = np.asarray(gamma_coeff_ref).T
        else:
            raise ValueError(
                f"Cannot compare coeffs: P(gamma_trial_wigner) shape {coeff_from_trial.shape} "
                f"vs Gamma_coeff_r shape {np.asarray(gamma_coeff_ref).shape}"
            )

    coeff_mx = max_diff(coeff_from_trial, gamma_coeff_ref)
    coeff_rms = rms_diff(coeff_from_trial, gamma_coeff_ref)

    print(f"[inverse-consistency:{label}] P(gamma_trial_wigner) vs Gamma_coeff_r: max|Δ|={coeff_mx:.6e}, rms|Δ|={coeff_rms:.6e}")
    if coeff_mx > warn_tol:
        print(f"[inverse-consistency:{label}] WARNING: coeff mismatch exceeds warn_tol={warn_tol:.1e}")

    if Gamma_k_coeff is not None:
        Gamma_k_coeff = np.asarray(Gamma_k_coeff)
        gamma_k_from_coeff = np.asarray(nufft_forward(gamma_coeff_ref))
        k_mx = max_diff(gamma_k_from_coeff, Gamma_k_coeff)
        k_rms = rms_diff(gamma_k_from_coeff, Gamma_k_coeff)
        print(f"[inverse-consistency:{label}] NUFFT_forward(Gamma_coeff_r) vs Gamma_k_coeff: max|Δ|={k_mx:.6e}, rms|Δ|={k_rms:.6e}")
        if k_mx > warn_tol:
            print(f"[inverse-consistency:{label}] WARNING: k-space mismatch exceeds warn_tol={warn_tol:.1e}")



# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================

def main():
    """Main workflow orchestrator."""
    # Configuration
    config = create_qcgrid()
    #config = create_cartesian()
    #config = create_ar_ar_lebedev()
    print(config.summary())

    config.rotation.enabled = True
    config.rotation.orientation_mode = "quaternion"
    
    config.solver.gmres_tol = 1e-5      # Reasonable linear solve tolerance
    config.solver.gmres_maxiter = 5   # Allow enough GMRES iterations
    config.solver.gmres_restart = 1    # Standard restart length
    config.solver.composite_simple_mixing = 0.2
    config.solver.composite_diis_mixing = 0.1
    config.solver.composite_simple_tol = 1e-2
    config.solver.composite_diis_tol = 1e-5
    config.solver.use_preconditioner = False  # Enable preconditioner for better convergence
    config.solver.composite_newton_strategy = "newton-gamma"
    enable_radial_animation = True
    radial_animation_every = 1
    radial_animation_output = f"{config.output.output_dir}/radial_profiles.mp4"
    radial_animation_bins = 200
    radial_animation_max_points = 20000
    wigner_lmax = 0
    wigner_w_orient = None
    wigner_svd_tol = 1e-10
    wigner_lam = 0.0
    wigner_oz_mode = "dense"
    #wigner_mixing_method = "picard"
    wigner_m_hist = 5
    wigner_ridge = 1e-12
    wigner_cache = True
    wigner_grid_id = None


    # Pipeline execution
    u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers, centers = \
        load_molecules(config)
    
    grid = setup_grid(config, centers, atomic_numbers=u_numbers, verbose=True)
    coords = grid["coords"]
    dV = grid["dV"]
    dx = grid.get("dx")
    layers_xyz = grid.get("layers_xyz")
    layers_numbering = grid.get("layers_numbering")
    
    diagnose_grid(grid, coords, dV, layers_numbering, verbose=True)
    
    euler_angles, euler_angles_deg, so3_grid = setup_rotation(config)

    if so3_grid is not None and wigner_lmax is not None:
        diagnose_wigner_operator_normalization(
            so3_grid.rotors,
            lmax=wigner_lmax,
            w_orient=wigner_w_orient,
            svd_tol=wigner_svd_tol,
            lam=wigner_lam,
            cache=wigner_cache,
            grid_id=wigner_grid_id,
        )
    
    estimate_memory(coords, config)
    
    u_grid = compute_potential(
        config, coords, euler_angles_deg,
        u_numbers, u_coords, v_numbers, v_coords, layers_xyz, grid,
        so3_grid=so3_grid,
    )

    print_section_header("ORIENTATION AXIS DIAGNOSTICS")
    print(f"u_grid shape: {u_grid.shape}")
    expected_orient = config.rotation.n_orientations if config.rotation.enabled else 1
    print(f"Expected orientation count from config: {expected_orient}")

    orientation_axis = None
    if u_grid.ndim >= 2:
        axis0_match = (u_grid.shape[0] == expected_orient)
        axis_last_match = (u_grid.shape[-1] == expected_orient)
        if axis0_match and not axis_last_match:
            orientation_axis = 0
            print("Detected orientation axis: axis=0 (first axis)")
        elif axis_last_match and not axis0_match:
            orientation_axis = -1
            print("Detected orientation axis: axis=-1 (last axis)")
        elif axis0_match and axis_last_match:
            print("Detected orientation axis: ambiguous (both first and last axes match expected count)")
        else:
            print("Detected orientation axis: ambiguous (neither first nor last axis matches expected count)")
    else:
        print("Detected orientation axis: none (u_grid appears scalar / single-orientation)")

    atol = 1e-12
    if u_grid.ndim >= 2 and expected_orient > 1:
        if orientation_axis == 0 and u_grid.shape[0] > 1:
            delta = float(np.max(np.abs(u_grid[0] - u_grid[1])))
            print(f"max|u_grid[0] - u_grid[1]| (axis=0 slice diff): {delta:.6e}")
            if np.isclose(delta, 0.0, atol=atol, rtol=0.0):
                print(f"u_grid appears isotropic within tolerance (atol={atol:.1e})")
        elif orientation_axis == -1 and u_grid.shape[-1] > 1:
            delta = float(np.max(np.abs(u_grid[..., 0] - u_grid[..., 1])))
            print(f"max|u_grid[...,0] - u_grid[...,1]| (axis=-1 slice diff): {delta:.6e}")
            if np.isclose(delta, 0.0, atol=atol, rtol=0.0):
                print(f"u_grid appears isotropic within tolerance (atol={atol:.1e})")
        else:
            print("Orientation axis is ambiguous; testing both layouts.")
            delta_axis0 = None
            delta_axis_last = None
            if u_grid.shape[0] > 1:
                delta_axis0 = float(np.max(np.abs(u_grid[0] - u_grid[1])))
                print(f"max|u_grid[0] - u_grid[1]| assuming axis=0: {delta_axis0:.6e}")
            if u_grid.shape[-1] > 1:
                delta_axis_last = float(np.max(np.abs(u_grid[..., 0] - u_grid[..., 1])))
                print(f"max|u_grid[...,0] - u_grid[...,1]| assuming axis=-1: {delta_axis_last:.6e}")
            if (
                delta_axis0 is not None and np.isclose(delta_axis0, 0.0, atol=atol, rtol=0.0)
            ) or (
                delta_axis_last is not None and np.isclose(delta_axis_last, 0.0, atol=atol, rtol=0.0)
            ):
                print(f"u_grid appears isotropic within tolerance (atol={atol:.1e})")
    elif expected_orient <= 1:
        print("Single-orientation setup; orientation slice comparison not applicable.")
    else:
        print("u_grid has insufficient dimensions for orientation-slice comparison.")

    diagnose_potential(u_grid, layers_xyz, verbose=True)
    
    # Use
    # Powers of two: 128, 256, 512
    # Smooth composites: 96, 120, 144, 160, 192, 240, 288, 320, 360, 384, 432, 480
    rotors = so3_grid.rotors if so3_grid is not None else None
    solver = create_solver(
        u_grid,
        config,
        coords,
        dV,
        dx=dx,
        nufft_shape=(160, 160, 160),
        rotors=rotors,
        lmax=wigner_lmax,
        w_orient=wigner_w_orient,
        svd_tol=wigner_svd_tol,
        lam=wigner_lam,
        oz_mode=wigner_oz_mode,
        #mixing_method=wigner_mixing_method,
        m_hist=wigner_m_hist,
        ridge=wigner_ridge,
        wigner_cache=wigner_cache,
        wigner_grid_id=wigner_grid_id,
    )

    if rotors is not None:
        diagnose_wigner_lmax0_equivalence(
            solver,
            rotors,
            lmax=wigner_lmax,
            w_orient=wigner_w_orient,
            svd_tol=wigner_svd_tol,
            lam=wigner_lam,
            cache=wigner_cache,
            grid_id=wigner_grid_id,
        )
    
    # h_sol, c_sol, dG_solv = solve_moz(
    #     solver, config,
    #     use_density_ramp=True,
    #     ramp_steps=5,
    #     ramp_start=0.00001
    # )

    frames = {"h": [], "c": [], "g": [], "gamma": []}
    r_centers = None
    if enable_radial_animation:
        idx, edges, bin_ids = _prepare_radial_binner(
            coords,
            max_points=radial_animation_max_points,
            n_bins=radial_animation_bins,
        )
        r_centers = 0.5 * (edges[:-1] + edges[1:])

        def radial_callback(iteration: int, h: np.ndarray, c: np.ndarray, residual: float) -> None:
            if iteration % radial_animation_every != 0:
                return
            h_prof = _radial_mean(h, idx, bin_ids, radial_animation_bins)
            c_prof = _radial_mean(c, idx, bin_ids, radial_animation_bins)
            frames["h"].append(h_prof)
            frames["c"].append(c_prof)
            frames["g"].append(1.0 + h_prof)
            frames["gamma"].append(h_prof - c_prof)
    else:
        radial_callback = None

    h_sol, c_sol, dG_solv = solve_moz(
        solver, config,
        use_temperature_ramp=True,
        temp_ramp_steps=1,
        temp_start=300.0,
        extra_callback=radial_callback,
    )

    analyze_solution(h_sol, c_sol, coords, config, verbose=True)

    visualize(coords, h_sol, c_sol, config, show_plots=False)

    if enable_radial_animation and frames["h"]:
        _write_radial_animation(frames, r_centers, radial_animation_output)
    
    print("\n" + "="*100)
    print("COMPUTATION COMPLETE!")
    print("="*100)
    print(f"System: {config.system_name}")
    print(f"Results saved in: {config.output.output_dir}/")



if __name__ == "__main__":
    main()
