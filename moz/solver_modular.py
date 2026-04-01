"""
Modular MOZ Solver with Pluggable Components

Flexible solver architecture supporting:
- Multiple closure relations (HNC, PY, MSA, KH)
- Multiple iteration strategies (Simple, Anderson, DIIS, Adaptive)
- Runtime switching between strategies
- Adaptive solver that auto-switches based on convergence
"""

import numpy as np
try:
    import numexpr as ne
except ImportError:
    ne = None
import os
import time
from typing import Union, Optional, Tuple, List, Dict
from scipy.sparse.linalg import LinearOperator
from concurrent.futures import ThreadPoolExecutor

from .closures import ClosureRelation, create_closure
from .strategies import IterationStrategy, create_strategy
from .free_energy import K_B_HARTREE_PER_K, compute_dG_solv
from .spatial_backend import NUFFTSpatialBackend
from .pipeline_so3_oz import oz_solve_gamma_wigner
from .angular_wigner import get_wigner_operator

# Configure NumPy threading
n_threads_env = int(os.cpu_count())

# NUFFT (CPU) optional dependency
import finufft
HAVE_FINUFFT = True


try:
    import pyfftw.interfaces.numpy_fft as fft
    import pyfftw
    HAVE_PYFFTW = True
    n_threads = n_threads_env
    os.environ['FFTW_NUM_THREADS'] = str(n_threads)
    # Disable cache thread; FFTs happen after sampling
    pyfftw.interfaces.cache.disable()
except ImportError:
    import numpy.fft as fft
    HAVE_PYFFTW = False
    n_threads = 1


def subtract_uniform_mode(arr, dV_weights, orient_axis=0, w_orient=None, mode="per_orientation"):
    """Remove the spatial uniform mode with one canonical implementation.

    Default behavior is per-orientation removal (no orientation coupling):
    each orientation channel has its own weighted spatial mean removed.
    """
    arr = np.asarray(arr)
    dV_weights = np.asarray(dV_weights, dtype=np.float64)
    w_sum = float(np.sum(dV_weights))
    if w_sum <= 0.0:
        return arr

    if arr.ndim == 1:
        mu = np.sum(arr * dV_weights) / w_sum
        return arr - mu

    orient_axis = int(orient_axis)
    if orient_axis < 0:
        orient_axis += arr.ndim
    if orient_axis < 0 or orient_axis >= arr.ndim:
        raise ValueError("orient_axis out of bounds")

    arr0 = np.moveaxis(arr, orient_axis, 0)
    spatial_axes = tuple(range(1, arr0.ndim))

    if mode == "global_orientation_weighted":
        if w_orient is None:
            w_orient = np.full(arr0.shape[0], 1.0 / arr0.shape[0], dtype=np.float64)
        else:
            w_orient = np.asarray(w_orient, dtype=np.float64)
            if w_orient.shape != (arr0.shape[0],):
                raise ValueError("w_orient must have shape (N_orient,)")
            ow_sum = float(np.sum(w_orient))
            if ow_sum <= 0.0:
                raise ValueError("w_orient must have positive sum")
            w_orient = w_orient / ow_sum

        mu_global = np.tensordot(w_orient, np.sum(arr0 * dV_weights, axis=spatial_axes) / w_sum, axes=(0, 0))
        out0 = arr0 - mu_global
    elif mode == "per_orientation":
        # Canonical behavior: remove weighted spatial mean independently per orientation.
        mu_omega = np.sum(arr0 * dV_weights, axis=spatial_axes) / w_sum
        reshape = (arr0.shape[0],) + (1,) * (arr0.ndim - 1)
        out0 = arr0 - mu_omega.reshape(reshape)
    else:
        raise ValueError("mode must be 'per_orientation' or 'global_orientation_weighted'")

    return np.moveaxis(out0, 0, orient_axis)


def subtract_weighted_spatial_mean(arr, w, orient_axis=0):
    """Backward-compatible wrapper around the canonical uniform-mode removal."""
    return subtract_uniform_mode(arr, w, orient_axis=orient_axis, mode="per_orientation")


class MOZSolver:
    """
    Modular Molecular Ornstein-Zernike solver.
    
    Supports pluggable closures and iteration strategies with runtime switching.
    
    Example
    -------
    ```python
    # Create solver with HNC closure and Anderson acceleration
    solver = MOZSolver(u_cart, beta, rho, dx, dV, 
                       closure='HNC', strategy='anderson')
    
    # Solve with automatic convergence
    h, c, dG = solver.solve(max_iter=10000, tol=1e-10)
    ```
    """
    
    def __init__(self, u_cart, beta, rho, dx, dV,
                 closure='HNC', strategy='anderson', closure_name: Optional[str] = None,
                 exp_cap=30.0, g_min=1e-6, grid_type: str = "cartesian",
                 py_compressibility: bool = False,
                 temperature_K: Optional[float] = None,
                 coords: Optional[np.ndarray] = None,
                 nufft_shape: Optional[Tuple[int, int, int]] = None,
                 nufft_eps: float = 1e-12,
                 angular_backend: str = "samples",
                 rotors: Optional[np.ndarray] = None,
                 lmax: int = 2,
                 w_orient: Optional[np.ndarray] = None,
                 svd_tol: float = 1e-10,
                 lam: float = 0.0,
                 oz_mode: str = "diagonal",
                 mixing: float = 0.2,
                 mixing_method: str = "picard",
                 m_hist: int = 5,
                 ridge: float = 1e-12,
                 tol: float = 1e-8,
                 max_iter: int = 200,
                 n_jobs: int = 1,
                 wigner_cache: bool = True,
                 wigner_grid_id: Optional[Union[int, str]] = None,
                 **kwargs):
        """
        Parameters
        ----------
        u_cart : ndarray
            Interaction potential in Hartree
        beta : float
            Inverse temperature (Hartree^-1)
        rho : float
            Number density (bohr^-3)
        dx : float
            Grid spacing (bohr)
        dV : float
            Volume element (bohr^3)
        temperature_K : float, optional
            Temperature in Kelvin. If not provided, it is inferred from ``beta``.
        coords : ndarray, optional
            Required for ``grid_type='layered_cavity'`` or ``grid_type='qc_grid'``.
            Array of shape ``(N, 3)`` giving the non-uniform quadrature points used
            by the NUFFT pipeline.
        nufft_shape : tuple of int, optional
            Mode counts ``(mx, my, mz)`` for the Type-3 NUFFT k-grid. Defaults to
            ``(64, 64, 64)`` when not provided.
        nufft_eps : float
            Requested NUFFT tolerance passed to :mod:`finufft` (default ``1e-12``).
        closure : str or ClosureRelation
            Closure type ('HNC', 'PY', 'MSA', 'KH') or object
        strategy : str or IterationStrategy
            Strategy type ('simple', 'anderson', 'diis', 'adaptive') or object
        exp_cap : float
            Exponential cap for numerical stability
        g_min : float
            Minimum g(r) value
        py_compressibility : bool
            If ``True`` and using a PY closure, report the compressibility-route
            solvation free energy instead of the default HNC functional.
        **kwargs : dict
            Additional parameters for closure/strategy
        """
        # System parameters
        self.u = u_cart.astype(np.float64)
        self._beta_internal = float(beta)
        self.rho = float(rho)
        self.dx = float(dx) if dx is not None else None
        self.dV = dV if grid_type in {"layered_cavity", "qc_grid"} else float(dV)
        if temperature_K is None:
            self.temperature_K = 1.0 / (self._beta_internal * K_B_HARTREE_PER_K)
        else:
            self.temperature_K = float(temperature_K)
        self.grid_type = grid_type
        self.exp_cap = float(exp_cap)
        self.g_min = float(g_min)
        self.py_compressibility = bool(py_compressibility)
        self._closure_name = closure  # Store for reconstruction
        self.wigner_closure = closure_name if closure_name is not None else closure
        self._closure_kwargs = {}
        self.angular_backend = str(angular_backend).lower()
        self.rotors = rotors
        self.lmax = int(lmax)
        self.w_orient = w_orient
        self.svd_tol = float(svd_tol)
        self.lam = float(lam)
        self.oz_mode = str(oz_mode)
        self.wigner_mixing = float(mixing)
        self.wigner_mixing_method = str(mixing_method)
        self.wigner_m_hist = int(m_hist)
        self.wigner_ridge = float(ridge)
        self.wigner_tol = float(tol)
        self.wigner_max_iter = int(max_iter)
        self.n_jobs = int(n_jobs)
        self.wigner_cache = bool(wigner_cache)
        self.wigner_grid_id = wigner_grid_id
        self.wigner_history = None
        
        # Grid dimensions / non-uniform metadata
        if self.grid_type in {"layered_cavity", "qc_grid"}:
            if coords is None:
                raise ValueError("coords must be provided for layered_cavity/qc_grid grids")
            if not HAVE_FINUFFT:
                raise ImportError("finufft is required for layered_cavity/qc_grid NUFFT workflow")

            coords = np.asarray(coords, dtype=float)
            if coords.ndim != 2 or coords.shape[1] != 3:
                raise ValueError("coords must have shape (N, 3) for layered_cavity/qc_grid")

            self.coords_phys = np.asarray(coords, dtype=float)
            self.coords = self.coords_phys
            self.x_nu = np.ascontiguousarray(self.coords_phys[:, 0], dtype=np.float64)
            self.y_nu = np.ascontiguousarray(self.coords_phys[:, 1], dtype=np.float64)
            self.z_nu = np.ascontiguousarray(self.coords_phys[:, 2], dtype=np.float64)
            dV_phys = np.broadcast_to(np.asarray(dV, dtype=float), self.x_nu.shape)
            # The physical volume element dV represents the integration weight
            # in real space for the Fourier integral quadrature.
            self.dV_weights = dV_phys
            self.dV_sum = float(np.sum(self.dV_weights))
            self.nufft_shape = tuple(nufft_shape) if nufft_shape is not None else (64, 64, 64)
            self.nufft_eps = float(nufft_eps)
            self._setup_type3_kgrid(self.coords_phys, self.nufft_shape)

            # Orientational dimension (optional)
            if self.u.ndim == 1:
                self.n_orient = None
            elif self.u.ndim == 2:
                self.n_orient = self.u.shape[0]
            else:
                raise ValueError("u_cart must be 1D or 2D for layered_cavity/qc_grid grids")
            self.Nx = self.Ny = self.Nz = None
        else:
            if self.u.ndim == 3:
                self.Nx, self.Ny, self.Nz = self.u.shape
                self.n_orient = None
            elif self.u.ndim == 4:
                self.n_orient, self.Nx, self.Ny, self.Nz = self.u.shape
            else:
                raise ValueError(f"u_cart must be 3D or 4D, got {self.u.shape}")
        
        # Precompute -beta*u
        self.neg_beta_u = -self.beta * self.u
        
        # Initialize state
        self.h = np.zeros_like(self.u)
        self.c = np.zeros_like(self.u)
        self.gamma = np.zeros_like(self.u)
        self.dG_solv = None

        # Setup FFT backend
        if self.grid_type in {"layered_cavity", "qc_grid"}:
            self.fft_backend = "finufft (NUFFT)"
        elif HAVE_PYFFTW:
            self.fft_backend = f"pyFFTW ({n_threads} threads)"
        else:
            self.fft_backend = "numpy.fft"
        
        # Create closure and strategy
        self.set_closure(closure, **kwargs)
        # Strategy parameters like ``mixing`` are explicit __init__ args (not in
        # kwargs), so thread them through explicitly to avoid silently falling
        # back to strategy defaults (e.g., SimpleMixing alpha=0.5).
        strategy_kwargs = dict(kwargs)
        strategy_kwargs.setdefault("mixing", mixing)
        self.set_strategy(strategy, **strategy_kwargs)
    
    @property
    def beta(self):
        """Get beta (1/kT)."""
        return self._beta_internal
    
    @beta.setter
    def beta(self, value):
        """Set beta and update neg_beta_u and closure."""
        self._beta_internal = float(value)
        # Recompute neg_beta_u with new beta
        self.neg_beta_u = -self._beta_internal * self.u
        # Recreate closure with updated neg_beta_u
        self.closure = create_closure(
            self._closure_name,
            self.neg_beta_u,
            self.exp_cap,
            **self._closure_kwargs,
        )
    
    def set_closure(self, closure: Union[str, ClosureRelation], **kwargs):
        """Set or change closure relation."""
        if isinstance(closure, str):
            self._closure_name = closure
            self._closure_kwargs = dict(kwargs)
            self.closure = create_closure(
                closure,
                self.neg_beta_u,
                self.exp_cap,
                **self._closure_kwargs,
            )
        else:
            self.closure = closure
    
    def set_strategy(self, strategy: Union[str, IterationStrategy], **kwargs):
        """Set or change iteration strategy."""
        if isinstance(strategy, str):
            # Filter kwargs to only include parameters relevant to each strategy
            strategy_kwargs = {}
            strategy_lower = strategy.lower()
            
            # SimpleMixing: mixing
            if strategy_lower == 'simple':
                if 'mixing' in kwargs:
                    strategy_kwargs['mixing'] = kwargs['mixing']
            
            # Anderson/DIIS: depth, mixing, min_iter
            elif strategy_lower in ('anderson', 'diis'):
                if 'depth' in kwargs:
                    strategy_kwargs['depth'] = kwargs['depth']
                if 'mixing' in kwargs:
                    strategy_kwargs['mixing'] = kwargs['mixing']
                if 'min_iter' in kwargs:
                    strategy_kwargs['min_iter'] = kwargs['min_iter']
            
            # Ng: depth, bootstrap_mixing, min_iter (NOT mixing)
            elif strategy_lower == 'ng':
                if 'depth' in kwargs:
                    strategy_kwargs['depth'] = kwargs['depth']
                if 'bootstrap_mixing' in kwargs:
                    strategy_kwargs['bootstrap_mixing'] = kwargs['bootstrap_mixing']
                if 'min_iter' in kwargs:
                    strategy_kwargs['min_iter'] = kwargs['min_iter']
            
            # Adaptive: mixing_init, mixing_min, mixing_max (NOT depth)
            elif strategy_lower == 'adaptive':
                # Use 'mixing' parameter as mixing_init if provided
                if 'mixing' in kwargs:
                    strategy_kwargs['mixing_init'] = kwargs['mixing']
                if 'mixing_init' in kwargs:
                    strategy_kwargs['mixing_init'] = kwargs['mixing_init']
                if 'mixing_min' in kwargs:
                    strategy_kwargs['mixing_min'] = kwargs['mixing_min']
                if 'mixing_max' in kwargs:
                    strategy_kwargs['mixing_max'] = kwargs['mixing_max']

            elif strategy_lower == 'newton':
                if 'gmres_alpha' in kwargs:
                    strategy_kwargs['alpha'] = kwargs['gmres_alpha']
                if 'gmres_tol' in kwargs:
                    strategy_kwargs['gmres_tol'] = kwargs['gmres_tol']
                if 'gmres_maxiter' in kwargs:
                    strategy_kwargs['gmres_maxiter'] = kwargs['gmres_maxiter']
                if 'gmres_restart' in kwargs:
                    strategy_kwargs['gmres_restart'] = kwargs['gmres_restart']
                if 'use_preconditioner' in kwargs:
                    strategy_kwargs['use_preconditioner'] = kwargs['use_preconditioner']
            elif strategy_lower == 'newton-l':
                if 'gmres_alpha' in kwargs:
                    strategy_kwargs['alpha'] = kwargs['gmres_alpha']
                if 'gmres_tol' in kwargs:
                    strategy_kwargs['gmres_tol'] = kwargs['gmres_tol']
                if 'gmres_maxiter' in kwargs:
                    strategy_kwargs['gmres_maxiter'] = kwargs['gmres_maxiter']
                if 'lgmres_inner_m' in kwargs:
                    strategy_kwargs['inner_m'] = kwargs['lgmres_inner_m']
                if 'lgmres_outer_k' in kwargs:
                    strategy_kwargs['outer_k'] = kwargs['lgmres_outer_k']
                if 'use_preconditioner' in kwargs:
                    strategy_kwargs['use_preconditioner'] = kwargs['use_preconditioner']
            elif strategy_lower == 'newton-gamma':
                if 'gmres_alpha' in kwargs:
                    strategy_kwargs['alpha'] = kwargs['gmres_alpha']
                if 'gmres_tol' in kwargs:
                    strategy_kwargs['gmres_tol'] = kwargs['gmres_tol']
                if 'gmres_maxiter' in kwargs:
                    strategy_kwargs['gmres_maxiter'] = kwargs['gmres_maxiter']
                if 'gmres_restart' in kwargs:
                    strategy_kwargs['gmres_restart'] = kwargs['gmres_restart']
                if 'use_preconditioner' in kwargs:
                    strategy_kwargs['use_preconditioner'] = kwargs['use_preconditioner']

            elif strategy_lower == 'composite':
                if 'composite_simple_tol' in kwargs:
                    strategy_kwargs['simple_tol'] = kwargs['composite_simple_tol']
                if 'composite_diis_tol' in kwargs:
                    strategy_kwargs['diis_tol'] = kwargs['composite_diis_tol']
                if 'composite_simple_mixing' in kwargs:
                    strategy_kwargs['simple_mixing'] = kwargs['composite_simple_mixing']
                if 'composite_diis_mixing' in kwargs:
                    strategy_kwargs['diis_mixing'] = kwargs['composite_diis_mixing']
                if 'mixing' in kwargs:
                    strategy_kwargs.setdefault('simple_mixing', kwargs['mixing'])
                    strategy_kwargs.setdefault('diis_mixing', kwargs['mixing'])
                if 'depth' in kwargs:
                    strategy_kwargs['depth'] = kwargs['depth']
                if 'composite_newton_strategy' in kwargs:
                    strategy_kwargs['newton_strategy'] = kwargs['composite_newton_strategy']
                if 'gmres_alpha' in kwargs:
                    strategy_kwargs['alpha'] = kwargs['gmres_alpha']
                if 'gmres_tol' in kwargs:
                    strategy_kwargs['gmres_tol'] = kwargs['gmres_tol']
                if 'gmres_maxiter' in kwargs:
                    strategy_kwargs['gmres_maxiter'] = kwargs['gmres_maxiter']
                if 'gmres_restart' in kwargs:
                    strategy_kwargs['gmres_restart'] = kwargs['gmres_restart']
                if 'lgmres_inner_m' in kwargs:
                    strategy_kwargs['inner_m'] = kwargs['lgmres_inner_m']
                if 'lgmres_outer_k' in kwargs:
                    strategy_kwargs['outer_k'] = kwargs['lgmres_outer_k']
                if 'use_preconditioner' in kwargs:
                    strategy_kwargs['use_preconditioner'] = kwargs['use_preconditioner']

            self.strategy = create_strategy(strategy, **strategy_kwargs)
        else:
            self.strategy = strategy
    
    def _fft_3d(self, arr):
        """3D FFT with optional zero-padding depending on grid type."""
        axes = (0, 1, 2) if arr.ndim == 3 else (1, 2, 3)

        if self.grid_type == "cartesian":
            # Symmetric padding for real-space convolution
            if arr.ndim == 3:
                pad_width = ((self.Nx//2, self.Nx - self.Nx//2),
                            (self.Ny//2, self.Ny - self.Ny//2),
                            (self.Nz//2, self.Nz - self.Nz//2))
            else:
                pad_width = ((0, 0),
                            (self.Nx//2, self.Nx - self.Nx//2),
                            (self.Ny//2, self.Ny - self.Ny//2),
                            (self.Nz//2, self.Nz - self.Nz//2))
            arr = np.pad(arr, pad_width, mode='constant')
        elif self.grid_type == "fft_cartesian":
            # No padding – grid already uses half-open interval aligned to FFT
            pass
        else:
            raise ValueError(f"Unsupported grid type for FFT: {self.grid_type}")

        arr_k = fft.fftn(arr, axes=axes) * self.dV
        return arr_k

    def _ifft_3d(self, arr_k):
        """Inverse 3D FFT, extracting original grid."""
        axes = (0, 1, 2) if arr_k.ndim == 3 else (1, 2, 3)

        arr = fft.ifftn(arr_k, axes=axes).real / self.dV

        if self.grid_type == "cartesian":
            # Extract original (unpadded) region
            if arr.ndim == 3:
                arr = arr[self.Nx//2:self.Nx//2+self.Nx,
                          self.Ny//2:self.Ny//2+self.Ny,
                          self.Nz//2:self.Nz//2+self.Nz]
            else:
                arr = arr[:,
                          self.Nx//2:self.Nx//2+self.Nx,
                          self.Ny//2:self.Ny//2+self.Ny,
                          self.Nz//2:self.Nz//2+self.Nz]
        elif self.grid_type == "fft_cartesian":
            # No cropping needed
            pass
        else:
            raise ValueError(f"Unsupported grid type for FFT: {self.grid_type}")

        return arr

    # ------------------------------------------------------------------
    # NUFFT pipeline for layered (non-uniform) grids
    # ------------------------------------------------------------------
    def _setup_type3_kgrid(self, coords: np.ndarray, nufft_shape: Tuple[int, int, int]) -> None:
        """Prepare a uniform k-grid for Type-3 NUFFT Fourier integrals."""
        coords = np.asarray(coords, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords must have shape (N, 3) for Type-3 NUFFT setup")

        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        spans = maxs - mins
        max_abs = np.max(np.abs(coords), axis=0)
        spans = np.where(spans > 0.0, spans, 2.0 * max_abs)
        if np.any(spans <= 0.0):
            raise ValueError("Cannot infer k-grid spacing from degenerate coordinates")

        mx, my, mz = nufft_shape
        dkx, dky, dkz = (2.0 * np.pi / spans[0],
                        2.0 * np.pi / spans[1],
                        2.0 * np.pi / spans[2])
        kx_1d = (np.arange(mx) - mx // 2) * dkx
        ky_1d = (np.arange(my) - my // 2) * dky
        kz_1d = (np.arange(mz) - mz // 2) * dkz
        kx, ky, kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")

        self.kgrid_shape = (mx, my, mz)
        self.kx = np.ascontiguousarray(kx.ravel(), dtype=np.float64)
        self.ky = np.ascontiguousarray(ky.ravel(), dtype=np.float64)
        self.kz = np.ascontiguousarray(kz.ravel(), dtype=np.float64)
        self.k_dvol = float(dkx * dky * dkz)

    def _nufft_forward(self, arr):
        """Type-3 NUFFT for Fourier integrals from non-uniform points to k-grid.
        
        Uses adaptive parallel execution for multiple orientations when n_orient > 1.
        """
        if arr.ndim == 1:
            # Single orientation case
            coeffs = (self.dV_weights * arr).astype(np.complex128)
            return finufft.nufft3d3(
                self.x_nu, self.y_nu, self.z_nu, coeffs,
                self.kx, self.ky, self.kz,
                isign=-1, eps=self.nufft_eps,
            ).reshape(self.kgrid_shape)
        
        # Multiple orientations - adaptive parallelization
        n_orient = arr.shape[0]
        out = np.empty((n_orient,) + self.kgrid_shape, dtype=np.complex128)
        
        # Adaptive parallelization based on problem size
        omp_threads = int(os.environ.get('OMP_NUM_THREADS', 1))
        n_points = len(self.x_nu)
        n_modes = np.prod(self.kgrid_shape)
        
        # Estimate cost per orientation (rough heuristic)
        cost_per_orient = n_points * np.log(n_modes)
        
        # Only parallelize if there's enough work per worker
        if cost_per_orient < 1e6 or n_orient <= 2:
            # Serial execution for small problems
            for i in range(n_orient):
                coeffs = (self.dV_weights * arr[i]).astype(np.complex128)
                out[i] = finufft.nufft3d3(
                    self.x_nu, self.y_nu, self.z_nu, coeffs,
                    self.kx, self.ky, self.kz,
                    isign=-1, eps=self.nufft_eps,
                ).reshape(self.kgrid_shape)
            return out
        
        # Parallel execution for larger problems
        def _forward_single(i):
            coeffs = (self.dV_weights * arr[i]).astype(np.complex128)
            return finufft.nufft3d3(
                self.x_nu, self.y_nu, self.z_nu, coeffs,
                self.kx, self.ky, self.kz,
                isign=-1, eps=self.nufft_eps,
            ).reshape(self.kgrid_shape)
        
        max_workers = min(n_orient, max(1, 64 // omp_threads))
        
        # Use ThreadPoolExecutor for parallel execution
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_forward_single, range(n_orient)))
        
        for i, result in enumerate(results):
            out[i] = result
        
        return out

    def _nufft_inverse(self, arr_k):
        """Type-3 NUFFT inverse Fourier integral from k-grid to non-uniform points.
        
        Uses adaptive parallel execution for multiple orientations when n_orient > 1.
        """
        scaling = self.k_dvol / (2.0 * np.pi) ** 3
        
        if arr_k.ndim == 3:
            # Single orientation case
            coeffs = (arr_k.ravel() * scaling).astype(np.complex128)
            spatial = finufft.nufft3d3(
                self.kx, self.ky, self.kz, coeffs,
                self.x_nu, self.y_nu, self.z_nu,
                isign=+1, eps=self.nufft_eps,
            )
            return spatial.real
        
        # Multiple orientations - adaptive parallelization
        n_orient = arr_k.shape[0]
        out = np.empty((n_orient, len(self.x_nu)), dtype=np.float64)
        
        # Adaptive parallelization based on problem size
        omp_threads = int(os.environ.get('OMP_NUM_THREADS', 1))
        n_points = len(self.x_nu)
        n_modes = np.prod(self.kgrid_shape)
        
        # Estimate cost per orientation (rough heuristic)
        cost_per_orient = n_modes * np.log(n_points)
        
        # Only parallelize if there's enough work per worker
        if cost_per_orient < 1e6 or n_orient <= 2:
            # Serial execution for small problems
            for i in range(n_orient):
                coeffs = (arr_k[i].ravel() * scaling).astype(np.complex128)
                spatial = finufft.nufft3d3(
                    self.kx, self.ky, self.kz, coeffs,
                    self.x_nu, self.y_nu, self.z_nu,
                    isign=+1, eps=self.nufft_eps,
                )
                out[i] = spatial.real
            return out
        
        # Parallel execution for larger problems
        def _inverse_single(i):
            coeffs = (arr_k[i].ravel() * scaling).astype(np.complex128)
            spatial = finufft.nufft3d3(
                self.kx, self.ky, self.kz, coeffs,
                self.x_nu, self.y_nu, self.z_nu,
                isign=+1, eps=self.nufft_eps,
            )
            return spatial.real
        
        max_workers = min(n_orient, max(1, 64 // omp_threads))
        
        # Use ThreadPoolExecutor for parallel execution
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_inverse_single, range(n_orient)))
        
        for i, result in enumerate(results):
            out[i] = result
        
        return out

    def _nufft_inverse_complex(self, arr_k):
        """Type-3 NUFFT inverse that preserves complex output."""
        scaling = self.k_dvol / (2.0 * np.pi) ** 3

        if arr_k.ndim == 3:
            coeffs = (arr_k.ravel() * scaling).astype(np.complex128)
            return finufft.nufft3d3(
                self.kx, self.ky, self.kz, coeffs,
                self.x_nu, self.y_nu, self.z_nu,
                isign=+1, eps=self.nufft_eps,
            )

        n_orient = arr_k.shape[0]
        out = np.empty((n_orient, len(self.x_nu)), dtype=np.complex128)
        omp_threads = int(os.environ.get('OMP_NUM_THREADS', 1))
        n_points = len(self.x_nu)
        n_modes = np.prod(self.kgrid_shape)
        cost_per_orient = n_modes * np.log(n_points)

        if cost_per_orient < 1e6 or n_orient <= 2:
            for i in range(n_orient):
                coeffs = (arr_k[i].ravel() * scaling).astype(np.complex128)
                out[i] = finufft.nufft3d3(
                    self.kx, self.ky, self.kz, coeffs,
                    self.x_nu, self.y_nu, self.z_nu,
                    isign=+1, eps=self.nufft_eps,
                )
            return out

        def _inverse_single(i):
            coeffs = (arr_k[i].ravel() * scaling).astype(np.complex128)
            return finufft.nufft3d3(
                self.kx, self.ky, self.kz, coeffs,
                self.x_nu, self.y_nu, self.z_nu,
                isign=+1, eps=self.nufft_eps,
            )

        max_workers = min(n_orient, max(1, 64 // omp_threads))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_inverse_single, range(n_orient)))

        for i, result in enumerate(results):
            out[i] = result
        return out
    
    def _solve_oz_kspace(self, c_k):
        """Solve OZ equation in k-space: gamma_k = rho*c_k^2 / (1 - rho*c_k)"""
        rho_c_k = self.rho * c_k
        denom = 1.0 - rho_c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        gamma_k = rho_c_k * c_k / denom_safe
        return gamma_k
    
    def _compute_error(self, arr1, arr2):
        """Compute RMSD (root mean square deviation) efficiently."""
        if np.iscomplexobj(arr1):
            arr1 = np.real_if_close(arr1, tol=1000)
            if np.iscomplexobj(arr1):
                arr1 = arr1.real
        if np.iscomplexobj(arr2):
            arr2 = np.real_if_close(arr2, tol=1000)
            if np.iscomplexobj(arr2):
                arr2 = arr2.real
        n_points = arr1.size
        
        # Avoid creating full diff array for large grids
        if n_points > 1e7:  # ~80MB threshold
            # Chunked computation for memory efficiency
            chunk_size = 1024 * 1024  # 1M elements per chunk
            arr1_flat = arr1.ravel()
            arr2_flat = arr2.ravel()
            
            error_sq = 0.0
            for i in range(0, n_points, chunk_size):
                chunk1 = arr1_flat[i:i+chunk_size]
                chunk2 = arr2_flat[i:i+chunk_size]
                diff_sq = ne.evaluate('(chunk1 - chunk2)**2')
                error_sq += np.sum(diff_sq)
            
            return float(np.sqrt(error_sq / n_points))
        else:
            diff_sq = ne.evaluate('(arr1 - arr2)**2')
            return float(np.sqrt(np.mean(diff_sq)))

    def _compute_closure_residual(self, gamma_trial, c):
        """Compute RMS closure residual (grid-size independent)."""
        c_trial = self.closure.apply(gamma_trial)
        if self.grid_type in {"layered_cavity", "qc_grid"}:
            c_k = self._nufft_forward(c_trial)
            h_k = ne.evaluate('c_k / (1.0 - rho * c_k)', local_dict={'c_k': c_k, 'rho': self.rho})
            h_oz = self._nufft_inverse(h_k)
        else:
            c_k = self._fft_3d(c_trial)
            h_k = ne.evaluate('c_k / (1.0 - rho * c_k)', local_dict={'c_k': c_k, 'rho': self.rho})
            h_oz = self._ifft_3d(h_k)
        gamma_oz = h_oz - c_trial
        exp_arg = self.closure.neg_beta_u + gamma_oz
        exp_cap = self.closure.exp_cap
        valid_mask = (exp_arg >= -exp_cap) & (exp_arg <= exp_cap) & (1.0 + h_oz > 0.0)
        if not np.any(valid_mask):
            return float("nan")

        beta_u = self.beta * self.u
        residual = ne.evaluate('c_trial + beta_u - h_oz + log1p(h_oz)')

        if self.grid_type in {"layered_cavity", "qc_grid"}:
            diff_sq = np.square(residual)
            weights = np.broadcast_to(self.dV_weights, diff_sq.shape)
            masked_weights = weights[valid_mask]
            if masked_weights.size == 0:
                return float("nan")
            return float(np.sqrt(np.sum(diff_sq[valid_mask] * masked_weights) / np.sum(masked_weights)))

        diff_sq = np.square(residual[valid_mask])
        return float(np.sqrt(np.mean(diff_sq)))

    def _compute_closure_residual_wigner(self, gamma_trial, c_trial, gamma_oz):
        """Compute RMS closure residual using Wigner OZ intermediates."""
        exp_arg = self.closure.neg_beta_u + gamma_oz
        exp_cap = self.closure.exp_cap
        h_oz = gamma_oz + c_trial
        valid_mask = (exp_arg >= -exp_cap) & (exp_arg <= exp_cap) & (1.0 + h_oz > 0.0)
        if not np.any(valid_mask):
            return float("nan")

        beta_u = self.beta * self.u
        residual = ne.evaluate('c_trial + beta_u - h_oz + log1p(h_oz)')

        if self.grid_type in {"layered_cavity", "qc_grid"}:
            diff_sq = np.square(residual)
            weights = np.broadcast_to(self.dV_weights, diff_sq.shape)
            masked_weights = weights[valid_mask]
            if masked_weights.size == 0:
                return float("nan")
            return float(np.sqrt(np.sum(diff_sq[valid_mask] * masked_weights) / np.sum(masked_weights)))

        diff_sq = np.square(residual[valid_mask])
        return float(np.sqrt(np.mean(diff_sq)))

    def _enforce_g_floor(self, h):
        """Enforce g(r) >= g_min."""
        h_min = self.g_min - 1.0
        return np.maximum(h, h_min)

    def _array_diag_summary(self, label, arr):
        """Print compact diagnostics for an array-like object."""
        arr_np = np.asarray(arr)
        arr_real = np.real_if_close(arr_np, tol=1000)
        mag = np.abs(arr_real)

        flat = arr_real.ravel()
        sample = flat[: min(5, flat.size)]
        print(f"      {label}: shape={arr_np.shape}, dtype={arr_np.dtype}")
        if np.iscomplexobj(arr_real):
            print(
                f"         |.| min={np.min(mag):.6e}, |.| max={np.max(mag):.6e}, "
                f"|.| mean={np.mean(mag):.6e}, rms={np.sqrt(np.mean(mag * mag)):.6e}"
            )
        else:
            print(
                f"         min={np.min(arr_real):.6e}, max={np.max(arr_real):.6e}, "
                f"mean={np.mean(arr_real):.6e}, rms={np.sqrt(np.mean(mag * mag)):.6e}"
            )
        print(f"         sample[0:{sample.size}]={np.array2string(sample, precision=6, suppress_small=False)}")

    def _print_first3_iteration_diagnostics(
        self,
        iteration,
        gamma_old,
        c,
        gamma_trial,
        gamma_new,
        oz_rms,
        *,
        use_wigner,
        intermediates=None,
        c_k=None,
        gamma_k=None,
    ):
        """Print expanded diagnostics for first 3 iterations."""
        print("\n" + "=" * 100)
        print(f"DETAILED ITERATION DIAGNOSTICS (iteration {iteration}/3)")
        print("=" * 100)
        print("   Step 1: Closure application")
        print("      c(r,Ω) = closure[γ_old(r,Ω)]")
        self._array_diag_summary("gamma_old", gamma_old)
        self._array_diag_summary("c", c)

        print("   Step 2: Fourier transform to k-space")
        if use_wigner:
            print("      C = P·c   (Wigner analysis), then C_k = F[C]")
            if intermediates is not None and "C" in intermediates:
                self._array_diag_summary("C (Wigner coeffs)", intermediates["C"])
            if intermediates is not None and "Ck" in intermediates:
                self._array_diag_summary("Ck", intermediates["Ck"])
        else:
            print("      c_k = F[c]")
            if c_k is not None:
                self._array_diag_summary("c_k", c_k)

        print("   Step 3: OZ nonlinear update in k-space")
        print("      γ_k = ρ·c_k² / (1 - ρ·c_k)")
        if use_wigner:
            if intermediates is not None and "Gamma_k" in intermediates:
                self._array_diag_summary("Gamma_k", intermediates["Gamma_k"])
        elif gamma_k is not None:
            self._array_diag_summary("gamma_k", gamma_k)

        print("   Step 4: Inverse transform")
        if use_wigner:
            print("      γ_trial = A·F⁻¹[Γ_k]")
            if intermediates is not None and "gamma_coeffs" in intermediates:
                self._array_diag_summary("gamma_coeffs", intermediates["gamma_coeffs"])
        else:
            print("      γ_trial = F⁻¹[γ_k]")
        self._array_diag_summary("gamma_trial", gamma_trial)

        print("   Step 5: Mixing / strategy update")
        print("      γ_new = strategy.update(γ_old, γ_trial)")
        self._array_diag_summary("gamma_new", gamma_new)

        print("   Step 6: Residual")
        print("      oz_rms = ||γ_trial - γ_old|| (configured RMS norm)")
        print(f"      oz_rms={oz_rms:.6e}")
        print("=" * 100)

    def _ensure_orient_axis_zero_for_diag(self, arr, n_orient, label, orient_axis=0):
        """Ensure orientation axis is axis=0 for diagnostics; transpose if needed."""
        arr = np.asarray(arr)
        requested_axis = int(orient_axis)
        if requested_axis != 0:
            raise ValueError("diagnostic helper currently expects orient_axis=0")

        before_shape = arr.shape
        transposed = False
        inferred_axis = None
        for ax, size in enumerate(arr.shape):
            if size == n_orient:
                inferred_axis = ax
                break

        if inferred_axis is None:
            print(f"WARNING [axis-check/{label}]: could not find an axis with size n_orient={n_orient} in shape={before_shape}")
            inferred_axis = 0

        if inferred_axis != 0:
            arr = np.moveaxis(arr, inferred_axis, 0)
            transposed = True

        print(f"axis-check/{label}: before={before_shape}, inferred_orient_axis={inferred_axis}, after={arr.shape}, transposed={transposed}")
        return arr, transposed, inferred_axis

    def _orient_mean_for_diag(self, arr, orient_axis=0):
        """Compute mean over orientation axis with explicit axis semantics."""
        return np.mean(arr, axis=int(orient_axis), keepdims=True)

    def _wigner_project_from_samples_for_diag(self, c_samples, p_matrix, orient_axis=0):
        """Project samples to Wigner coefficients with explicit orient_axis=0.

        Parameters
        ----------
        c_samples : ndarray
            Shape ``(NΩ, spatial...)`` when ``orient_axis=0``.
        p_matrix : ndarray
            Shape ``(M, NΩ)``.

        Returns
        -------
        ndarray
            Shape ``(M, spatial...)``.
        """
        if int(orient_axis) != 0:
            raise ValueError("_wigner_project_from_samples_for_diag requires orient_axis=0")
        return np.tensordot(p_matrix, c_samples, axes=(1, 0))

    def _forward_samples_for_diag(self, arr, orient_axis=0):
        """Forward transform for samples-shaped arrays with explicit orient_axis=0."""
        if int(orient_axis) != 0:
            raise ValueError("_forward_samples_for_diag requires orient_axis=0")
        if self.grid_type in {"layered_cavity", "qc_grid"}:
            return self._nufft_forward(arr)
        return self._fft_3d(arr)

    def _print_oz_kspace_nonlinear_diag(self, field_k, rho, label):
        """Print denominator/amplification diagnostics for OZ nonlinear update."""
        field_k = np.asarray(field_k)
        denom = 1.0 - rho * field_k
        abs_denom = np.abs(denom)

        min_idx_flat = int(np.argmin(abs_denom))
        min_idx = np.unravel_index(min_idx_flat, abs_denom.shape)
        min_abs_denom = float(abs_denom[min_idx])
        ck_abs = np.abs(field_k)
        ck_abs_at_min = float(ck_abs[min_idx])

        eps = 1e-14
        denom_safe = np.where(abs_denom < eps, eps, denom)
        amp = np.abs(rho * field_k * field_k / denom_safe)
        max_amp = float(np.max(amp))
        max_amp_idx = np.unravel_index(int(np.argmax(amp)), amp.shape)

        print(f"{label}: denom shape = {denom.shape}")
        print(f"{label}: min_abs_denom = min(|1 - rho*c_k|) = {min_abs_denom:.6e}")
        print(f"{label}: min_abs_denom index = {min_idx}")
        print(f"{label}: |c_k| at min_abs_denom index = {ck_abs_at_min:.6e}")
        print(f"{label}: max amplification estimate = max(|rho*c_k^2/denom|) = {max_amp:.6e}")
        print(f"{label}: max amplification index = {max_amp_idx}")

        if min_abs_denom < 1e-10:
            print(f"{label}: WARNING -> very small denominator detected; may explain divergence")
        elif min_abs_denom < 1e-6:
            print(f"{label}: NOTE -> moderately small denominator; could contribute to divergence")
        else:
            print(f"{label}: denominator appears well-conditioned at this step")

        return denom

    def _print_iteration1_wigner_samples_divergence_diag(
        self,
        c_samples,
        rotors,
        gamma_trial_wigner,
        intermediates,
    ):
        """Compare Wigner vs samples paths at iteration 1 for general lmax."""
        orient_axis = 0
        c_samples = np.asarray(c_samples)
        gamma_trial_wigner = np.asarray(gamma_trial_wigner)
        n_orient = int(np.asarray(rotors).shape[0])

        def _shape_line(label, arr, axis):
            arr = np.asarray(arr)
            print(
                f"   {label}: shape={arr.shape}, ndim={arr.ndim}, "
                f"orient_axis={axis}, dtype={arr.dtype}"
            )

        def _stats_line(label, arr):
            arr = np.asarray(arr)
            mag = np.abs(arr)
            rms = float(np.sqrt(np.mean(mag * mag)))
            print(
                f"   {label}: max|.|={float(np.max(mag)):.6e}, "
                f"mean|.|={float(np.mean(mag)):.6e}, rms|.|={rms:.6e}"
            )

        def _rmsdiff(a, b):
            d = np.asarray(a) - np.asarray(b)
            return float(np.sqrt(np.mean(np.abs(d) ** 2)))

        def _inverse_samples_for_diag(arr_k, orient_axis=0):
            if int(orient_axis) != 0:
                raise ValueError("_inverse_samples_for_diag requires orient_axis=0")
            if self.grid_type in {"layered_cavity", "qc_grid"}:
                return self._nufft_inverse(arr_k)
            return self._ifft_3d(arr_k)

        print("\n" + "=" * 100)
        print("ITERATION-1 WIGNER VS SAMPLES DIVERGENCE DIAGNOSTIC")
        print("=" * 100)

        # (1) after closure: enforce orientation axis convention
        c_samples, c_transposed, _ = self._ensure_orient_axis_zero_for_diag(
            c_samples,
            n_orient,
            label="c_samples(after closure)",
            orient_axis=orient_axis,
        )
        print("after closure")
        print(f"   assumed orient_axis before Wigner projection: {orient_axis}")
        _shape_line("c_samples", c_samples, orient_axis)
        if c_transposed:
            print("   NOTE: transpose/moveaxis applied to enforce orient_axis=0")

        if c_samples.shape[0] != n_orient:
            print(f"WARNING: expected c_samples.shape[0]==n_orient ({c_samples.shape[0]} != {n_orient})")
        assert c_samples.shape[0] == n_orient, "c orientation axis mismatch"

        c_mean = self._orient_mean_for_diag(c_samples, orient_axis=orient_axis)
        c_mean, cmean_transposed, _ = self._ensure_orient_axis_zero_for_diag(
            c_mean,
            n_orient=1,
            label="c_mean",
            orient_axis=orient_axis,
        )
        _shape_line("c_mean", c_mean, orient_axis)
        if cmean_transposed:
            print("   NOTE: transpose/moveaxis applied on c_mean to enforce orient_axis=0")
        spread_c = float(np.max(np.abs(c_samples - np.broadcast_to(c_mean, c_samples.shape))))
        print(f"   spread_c = max|c - meanΩ(c)| = {spread_c:.6e}")

        # Build A/P and explicit Wigner projection
        A, P, _, _ = get_wigner_operator(
            np.asarray(rotors),
            int(self.lmax),
            w=self.w_orient,
            svd_tol=self.svd_tol,
            lam=self.lam,
            cache=self.wigner_cache,
            grid_id=self.wigner_grid_id,
        )
        m_coeff = int(A.shape[1])
        print(f"   A shape={A.shape}, P shape={P.shape}, M={m_coeff}, NΩ={n_orient}")

        print("Wigner C vs mean")
        print(f"   assumed orient_axis before Wigner projection: {orient_axis}")
        C_from_P = self._wigner_project_from_samples_for_diag(c_samples, P, orient_axis=orient_axis)
        C_mean = self._wigner_project_from_samples_for_diag(
            np.broadcast_to(c_mean, c_samples.shape),
            P,
            orient_axis=orient_axis,
        )
        _shape_line("C_from_P", C_from_P, orient_axis)
        _shape_line("C_mean(projected)", C_mean, orient_axis)
        print(f"   max|C_from_P - C_mean| = {float(np.max(np.abs(C_from_P - C_mean))):.6e}")

        # (3) Forward transform comparisons in coefficient space
        Ck_from_Wigner = self._forward_samples_for_diag(C_from_P, orient_axis=orient_axis)
        Ck_from_mean = self._forward_samples_for_diag(C_mean, orient_axis=orient_axis)

        print("Wigner Ck vs mean")
        _shape_line("Ck_from_Wigner", Ck_from_Wigner, orient_axis)
        _shape_line("Ck_from_mean", Ck_from_mean, orient_axis)
        print(f"   max|Ck_from_Wigner - Ck_from_mean| = {float(np.max(np.abs(Ck_from_Wigner - Ck_from_mean))):.6e}")

        # (4) Samples path forward transform comparison with explicit orient_axis=0
        c_samples, _, _ = self._ensure_orient_axis_zero_for_diag(
            c_samples,
            n_orient,
            label="c_samples(before samples FFT)",
            orient_axis=orient_axis,
        )
        c_k_samples = self._forward_samples_for_diag(c_samples, orient_axis=orient_axis)
        c_mean_broadcast = np.broadcast_to(c_mean, c_samples.shape)
        c_k_mean = self._forward_samples_for_diag(c_mean_broadcast, orient_axis=orient_axis)

        print("samples c_k vs mean")
        _shape_line("c_k_samples", c_k_samples, orient_axis)
        _shape_line("c_k_mean", c_k_mean, orient_axis)
        if c_k_samples.shape[0] != n_orient:
            print(f"WARNING: expected c_k_samples.shape[0]==n_orient ({c_k_samples.shape[0]} != {n_orient})")
        assert c_k_samples.shape[0] == n_orient, "c_k_samples orientation axis mismatch"
        print(f"   max|c_k_samples - c_k_mean| = {float(np.max(np.abs(c_k_samples - c_k_mean))):.6e}")

        # (5) Continue Step 3/4 in k-space for diagnostics
        rho = float(self.rho)
        eps = 1e-14

        def _gamma_k(field_k):
            denom = 1.0 - rho * field_k
            denom_safe = np.where(np.abs(denom) < eps, eps, denom)
            return rho * field_k * field_k / denom_safe

        gamma_k_Wigner = _gamma_k(Ck_from_Wigner)
        gamma_k_Wigner_mean = _gamma_k(Ck_from_mean)
        gamma_k_samples = _gamma_k(c_k_samples)
        gamma_k_samples_mean = _gamma_k(c_k_mean)

        print("OZ nonlinear update diagnostics (k-space)")
        denom_Wigner = self._print_oz_kspace_nonlinear_diag(
            Ck_from_Wigner,
            rho,
            label="WIGNER",
        )
        denom_samples = self._print_oz_kspace_nonlinear_diag(
            c_k_samples,
            rho,
            label="SAMPLES",
        )
        _shape_line("denom_Wigner", denom_Wigner, orient_axis)
        _shape_line("denom_samples", denom_samples, orient_axis)

        print("gamma_k differences")
        _shape_line("gamma_k_Wigner", gamma_k_Wigner, orient_axis)
        _shape_line("gamma_k_Wigner_mean", gamma_k_Wigner_mean, orient_axis)
        _shape_line("gamma_k_samples", gamma_k_samples, orient_axis)
        _shape_line("gamma_k_samples_mean", gamma_k_samples_mean, orient_axis)
        print(
            f"   max|gamma_k_Wigner - gamma_k_Wigner_mean| = "
            f"{float(np.max(np.abs(gamma_k_Wigner - gamma_k_Wigner_mean))):.6e}"
        )
        print(
            f"   max|gamma_k_samples - gamma_k_samples_mean| = "
            f"{float(np.max(np.abs(gamma_k_samples - gamma_k_samples_mean))):.6e}"
        )

        gamma_k_samples_mean_over_orient = self._orient_mean_for_diag(
            gamma_k_samples,
            orient_axis=orient_axis,
        )
        gamma_k_samples_mean_over_orient = np.broadcast_to(
            gamma_k_samples_mean_over_orient,
            gamma_k_Wigner.shape,
        )
        print(
            f"   max|gamma_k_Wigner - meanΩ(gamma_k_samples)| = "
            f"{float(np.max(np.abs(gamma_k_Wigner - gamma_k_samples_mean_over_orient))):.6e}"
        )

        # ------------------------------------------------------------------
        # STEP 4 (INVERSE + SYNTHESIS) NORMALIZATION DIAGNOSTICS
        # ------------------------------------------------------------------
        print("\nSTEP 4 (INVERSE + SYNTHESIS) NORMALIZATION DIAGNOSTICS")
        print("-" * 100)

        Gamma_k_coeff = np.asarray(intermediates.get("Gamma_k", gamma_k_Wigner))
        Gamma_coeff_r = _inverse_samples_for_diag(Gamma_k_coeff, orient_axis=orient_axis)
        gamma_synth_samples = np.tensordot(A, Gamma_coeff_r, axes=(1, 0))
        gamma_trial_samples = _inverse_samples_for_diag(gamma_k_samples, orient_axis=orient_axis)

        _shape_line("Gamma_k_coeff", Gamma_k_coeff, orient_axis)
        _stats_line("Gamma_k_coeff", Gamma_k_coeff)
        _shape_line("Gamma_coeff_r", Gamma_coeff_r, orient_axis)
        _stats_line("Gamma_coeff_r", Gamma_coeff_r)
        _shape_line("gamma_synth_samples", gamma_synth_samples, orient_axis)
        _stats_line("gamma_synth_samples", gamma_synth_samples)
        _shape_line("gamma_trial_wigner", gamma_trial_wigner, orient_axis)
        _stats_line("gamma_trial_wigner", gamma_trial_wigner)
        _shape_line("gamma_trial_samples", gamma_trial_samples, orient_axis)
        _stats_line("gamma_trial_samples", gamma_trial_samples)

        assert gamma_trial_wigner.shape[0] == n_orient, "gamma_trial_wigner orientation axis mismatch"
        assert Gamma_coeff_r.shape[0] == m_coeff, "Gamma_coeff_r coefficient axis mismatch"

        norm_coeff_r = float(np.linalg.norm(Gamma_coeff_r.ravel()))
        norm_synth = float(np.linalg.norm(gamma_synth_samples.ravel()))
        norm_wigner = float(np.linalg.norm(gamma_trial_wigner.ravel()))
        norm_samples = float(np.linalg.norm(gamma_trial_samples.ravel()))
        mean_samples = self._orient_mean_for_diag(gamma_trial_samples, orient_axis=orient_axis)
        norm_mean_samples = float(np.linalg.norm(mean_samples.ravel()))

        tiny = 1e-30
        r1 = norm_synth / max(norm_coeff_r, tiny)
        r2 = norm_wigner / max(norm_synth, tiny)
        r3 = norm_mean_samples / max(norm_coeff_r, tiny)

        print(f"   ||Gamma_coeff_r|| = {norm_coeff_r:.6e}")
        print(f"   ||gamma_synth_samples|| = {norm_synth:.6e}")
        print(f"   ||gamma_trial_wigner|| = {norm_wigner:.6e}")
        print(f"   ||gamma_trial_samples|| = {norm_samples:.6e}")
        print(f"   r1 = ||gamma_synth_samples|| / ||Gamma_coeff_r|| = {r1:.6e}")
        print(f"   r2 = ||gamma_trial_wigner|| / ||gamma_synth_samples|| = {r2:.6e}")
        print(f"   r3 = ||meanΩ(gamma_trial_samples)|| / ||Gamma_coeff_r|| = {r3:.6e}")

        diff_ws = gamma_trial_wigner - gamma_synth_samples
        print(
            f"   max|gamma_trial_wigner - gamma_synth_samples| = "
            f"{float(np.max(np.abs(diff_ws))):.6e}"
        )
        print(f"   rms(gamma_trial_wigner - gamma_synth_samples) = {_rmsdiff(gamma_trial_wigner, gamma_synth_samples):.6e}")

        gamma_mean_samples = self._orient_mean_for_diag(gamma_trial_samples, orient_axis=orient_axis)
        gamma0 = gamma_trial_wigner[0:1]
        print(
            f"   max|gamma_trial_wigner[Ω=0] - meanΩ(gamma_trial_samples)| = "
            f"{float(np.max(np.abs(gamma0 - gamma_mean_samples))):.6e}"
        )
        print(
            f"   rms(gamma_trial_wigner[Ω=0] - meanΩ(gamma_trial_samples)) = "
            f"{_rmsdiff(gamma0, gamma_mean_samples):.6e}"
        )

        AP = A @ P
        PA = P @ A
        I_coeff = np.eye(PA.shape[0], dtype=PA.dtype)
        print(f"   ||AP - AP@AP||_F = {float(np.linalg.norm(AP - AP @ AP)):.6e}")
        print(f"   ||P@A - I||_F = {float(np.linalg.norm(PA - I_coeff)):.6e}")

        rng = np.random.default_rng(0)
        coeff_true = rng.standard_normal((m_coeff,)) + 1j * rng.standard_normal((m_coeff,))
        u = A @ coeff_true
        coeff_hat = P @ u
        rel_err = float(np.linalg.norm(coeff_hat - coeff_true) / max(np.linalg.norm(coeff_true), 1e-30))
        print(f"   random coeff check: ||P(A(coeff_true)) - coeff_true|| / ||coeff_true|| = {rel_err:.6e}")
        print("=" * 100)

    def solve(self, max_iter=100000, tol=1e-10, print_every=100, 
              gamma_init=None, verbose=True, callback=None, print_header=True):
        """
        Solve MOZ equations.
        
        Parameters
        ----------
        max_iter : int
            Maximum iterations
        tol : float
            Convergence tolerance (L2 norm)
        print_every : int
            Print frequency
        gamma_init : ndarray, optional
            Initial gamma guess
        verbose : bool
            Print progress
        callback : callable, optional
            Function called after each iteration with signature:
            callback(iteration, h_current, c_current, residual)
        print_header : bool
            Print full header (False when called from ramping routines)
        
        Returns
        -------
        h, c, dG_solv : tuple
            Solution arrays and solvation free energy (``kcal/mol``)
        """
        use_wigner = self.angular_backend == "wigner"
        wigner_spatial_backend = None
        wigner_rotors = None
        if use_wigner:
            if self.grid_type in {"layered_cavity", "qc_grid"}:
                if self.u.ndim != 2:
                    raise ValueError("wigner backend requires u_cart with shape (NΩ, N_points)")
            elif self.u.ndim != 4:
                raise ValueError("wigner backend requires u_cart with shape (NΩ, Nx, Ny, Nz)")
            if self.u.shape[0] <= 1 or self.rotors is None:
                use_wigner = False
            else:
                wigner_rotors = np.asarray(self.rotors)
                if wigner_rotors.shape[0] != self.u.shape[0]:
                    raise ValueError("rotors length must match the orientation axis of u_cart")
                if self.grid_type in {"layered_cavity", "qc_grid"}:
                    wigner_spatial_backend = NUFFTSpatialBackend(
                        r_shape=(self.coords_phys.shape[0],),
                        k_shape=self.kgrid_shape,
                        forward_op=self._nufft_forward,
                        inverse_op=self._nufft_inverse_complex,
                    )
        if verbose:
            if print_header:
                self._print_header(max_iter, tol, print_every)
            self._print_system()
            if use_wigner:
                print("Angular backend       : wigner\n")
        
        # Initialize
        if gamma_init is not None:
            gamma_old = gamma_init.copy()
        elif np.any(self.h != 0) or np.any(self.c != 0):
            # Use loaded initial guess if available
            gamma_old = self.h - self.c
            if verbose:
                print(f"                       *** Starting from initial guess ***                      ")

        else:
            gamma_old = np.zeros_like(self.u)
        
        # Reset strategy state
        self.strategy.reset()
        
        # Pre-allocate arrays that are reused every iteration
        # Note: We pre-allocate what we can, but FFT/NUFFT transforms
        # may create new arrays internally for efficiency
        gamma_trial = np.empty_like(self.u)
        wigner_history = None
        if use_wigner:
            wigner_history = {"rel": [], "n_iter": 0, "converged": False}
        
        # Main loop
        last_error = None
        for iteration in range(1, max_iter + 1):
            iter_start = time.time()
            intermediates = None
            c_k = None
            gamma_k = None

            # Step 1-4: Closure + unified uniform-mode removal + OZ solve
            c = self.closure.apply(gamma_old)
            if self.grid_type in {"layered_cavity", "qc_grid"}:
                # Centralize uniform-mode removal exactly once for both branches.
                c_pre = c
                c = subtract_uniform_mode(
                    c,
                    self.dV_weights,
                    orient_axis=0,
                    mode="per_orientation",
                )
                if verbose and iteration == 1:
                    print(
                        "uniform-mode preprocessing (shared):",
                        f"max|Δc|={float(np.max(np.abs(c - c_pre))):.6e},",
                        f"rms|Δc|={float(np.sqrt(np.mean(np.abs(c - c_pre) ** 2))):.6e}",
                    )
                    c_axis0 = np.moveaxis(c, 0, 0)
                    spatial_axes = tuple(range(1, c_axis0.ndim))
                    mu_omega = np.sum(c_axis0 * self.dV_weights, axis=spatial_axes) / self.dV_sum
                    print(
                        "uniform-mode preprocessing (shared): per-orientation weighted means",
                        np.array2string(mu_omega, precision=6, suppress_small=False),
                    )

            if use_wigner:
                gamma_trial, intermediates = oz_solve_gamma_wigner(
                    gamma_old,
                    self.closure,
                    wigner_rotors,
                    self.lmax,
                    self.rho,
                    c_samples_input=c,
                    w_orient=self.w_orient,
                    svd_tol=self.svd_tol,
                    lam=self.lam,
                    oz_mode=self.oz_mode,
                    orient_axis=0,
                    spatial_backend=wigner_spatial_backend,
                    cache=self.wigner_cache,
                    grid_id=self.wigner_grid_id,
                    return_intermediates=True,
                    debug=(verbose and iteration == 1),
                )
                c_w = intermediates["c"]
                if verbose and iteration == 1:
                    print(
                        "uniform-mode preprocessing consistency (samples vs wigner input):",
                        f"max|Δc|={float(np.max(np.abs(c_w - c))):.6e},",
                        f"rms|Δc|={float(np.sqrt(np.mean(np.abs(c_w - c) ** 2))):.6e}",
                    )
                c = c_w
                if np.iscomplexobj(gamma_trial):
                    gamma_trial = np.real_if_close(gamma_trial, tol=1000)
                    if np.iscomplexobj(gamma_trial):
                        gamma_trial = gamma_trial.real
                if np.iscomplexobj(c):
                    c = np.real_if_close(c, tol=1000)
                    if np.iscomplexobj(c):
                        c = c.real

                if verbose and iteration == 1:
                    self._print_iteration1_wigner_samples_divergence_diag(
                        c_samples=c,
                        rotors=wigner_rotors,
                        gamma_trial_wigner=gamma_trial,
                        intermediates=intermediates,
                    )
            else:
                c_k = self._nufft_forward(c) if self.grid_type in {"layered_cavity", "qc_grid"} else self._fft_3d(c)
                rho = self.rho
                gamma_k = ne.evaluate('rho * c_k * c_k / (1.0 - rho * c_k)')
                gamma_trial[:] = self._nufft_inverse(gamma_k) if self.grid_type in {"layered_cavity", "qc_grid"} else self._ifft_3d(gamma_k)
            
            # Step 5: Update with strategy
            gamma_new = self.strategy.update(
                gamma_old,
                gamma_trial,
                iteration,
                solver=self,
                verbose=verbose,
                error=last_error,
            )
            if use_wigner and np.iscomplexobj(gamma_new):
                gamma_new = np.real_if_close(gamma_new, tol=1000)
                if np.iscomplexobj(gamma_new):
                    gamma_new = gamma_new.real
            
            # Step 6: Check convergence (OZ fixed-point RMS residual)
            if self.grid_type in {"layered_cavity", "qc_grid"}:
                diff_sq = ne.evaluate('(gamma_trial - gamma_old)**2')
                if diff_sq.ndim > 1:
                    # Normalize by NΩ so multi-orientation residuals are on the
                    # same per-orientation scale as single-orientation solves.
                    n_orient = diff_sq.shape[0]
                    oz_rms = float(
                        np.sqrt(
                            np.sum(diff_sq * self.dV_weights)
                            / (self.dV_sum * n_orient)
                        )
                    )
                else:
                    oz_rms = float(np.sqrt(np.sum(diff_sq * self.dV_weights) / self.dV_sum))
            else:
                diff_sq = ne.evaluate('(gamma_trial - gamma_old)**2')
                oz_rms = float(np.sqrt(np.mean(diff_sq)))

            if np.isnan(oz_rms):
                raise RuntimeError(f"NaN at iteration {iteration}")

            if verbose and iteration <= 3:
                self._print_first3_iteration_diagnostics(
                    iteration,
                    gamma_old,
                    c,
                    gamma_trial,
                    gamma_new,
                    oz_rms,
                    use_wigner=use_wigner,
                    intermediates=intermediates,
                    c_k=c_k,
                    gamma_k=gamma_k,
                )
            if use_wigner:
                wigner_history["rel"].append(oz_rms)
                wigner_history["n_iter"] = iteration
            
            # Compute iteration time
            iter_time = time.time() - iter_start
            
            # Compute diagnostics for printing
            converged = oz_rms < tol
            if verbose and (iteration % print_every == 0 or iteration == 1 or converged):
                rmsd_dg = self._compute_error(gamma_new, gamma_old)
                h_max, c_max, g_min = self._compute_diagnostics(gamma_new, c)
                if use_wigner:
                    c_oz = self.closure.apply(gamma_trial)
                    if self.grid_type in {"layered_cavity", "qc_grid"}:
                        c_oz = subtract_uniform_mode(
                            c_oz,
                            self.dV_weights,
                            orient_axis=0,
                            mode="per_orientation",
                        )
                    gamma_oz, oz_intermediates = oz_solve_gamma_wigner(
                        gamma_trial,
                        self.closure,
                        wigner_rotors,
                        self.lmax,
                        self.rho,
                        c_samples_input=c_oz,
                        w_orient=self.w_orient,
                        svd_tol=self.svd_tol,
                        lam=self.lam,
                        oz_mode=self.oz_mode,
                        orient_axis=0,
                        spatial_backend=wigner_spatial_backend,
                        cache=self.wigner_cache,
                        grid_id=self.wigner_grid_id,
                        return_intermediates=True,
                        debug=False,
                    )
                    if np.iscomplexobj(gamma_oz):
                        gamma_oz = np.real_if_close(gamma_oz, tol=1000)
                        if np.iscomplexobj(gamma_oz):
                            gamma_oz = gamma_oz.real
                    closure_residual = self._compute_closure_residual_wigner(
                        gamma_trial,
                        oz_intermediates["c"],
                        gamma_oz,
                    )
                else:
                    closure_residual = self._compute_closure_residual(gamma_trial, c)
                self._print_progress(
                    iteration, oz_rms, rmsd_dg, closure_residual, h_max, c_max, g_min, iter_time
                )
            
            # Call user callback if provided
            if callback is not None:
                # Compute current h and c for callback
                c_current = self.closure.apply(gamma_new)
                h_current = gamma_new + c_current
                if use_wigner:
                    if np.iscomplexobj(c_current):
                        c_current = np.real_if_close(c_current, tol=1000)
                        if np.iscomplexobj(c_current):
                            c_current = c_current.real
                    if np.iscomplexobj(h_current):
                        h_current = np.real_if_close(h_current, tol=1000)
                        if np.iscomplexobj(h_current):
                            h_current = h_current.real
                
                try:
                    callback(iteration, h_current, c_current, oz_rms)
                except RuntimeError as e:
                    # Save current state before re-raising (e.g., user pressed ESC)
                    self.gamma = gamma_new
                    self.c = c_current
                    self.h = h_current

                    raise e
            
            if converged:
                if verbose:
                    self._print_converged(iteration, oz_rms, tol)

                if use_wigner:
                    wigner_history["converged"] = True
                
                # Finalize
                self.gamma = gamma_new
                self.c = self.closure.apply(self.gamma)
                self.h = self.gamma + self.c
                if use_wigner:
                    if np.iscomplexobj(self.gamma):
                        self.gamma = np.real_if_close(self.gamma, tol=1000)
                        if np.iscomplexobj(self.gamma):
                            self.gamma = self.gamma.real
                    if np.iscomplexobj(self.c):
                        self.c = np.real_if_close(self.c, tol=1000)
                        if np.iscomplexobj(self.c):
                            self.c = self.c.real
                    if np.iscomplexobj(self.h):
                        self.h = np.real_if_close(self.h, tol=1000)
                        if np.iscomplexobj(self.h):
                            self.h = self.h.real
                self.h = self._enforce_g_floor(self.h)
                self.wigner_history = wigner_history if use_wigner else None

                self.dG_solv = compute_dG_solv(
                    self.closure.name,
                    self.h,
                    self.c,
                    self.rho,
                    self.dV,
                    py_compressibility=self.py_compressibility,
                    temperature_K=self.temperature_K,
                )

                if verbose:
                    print(f"   Solvation free energy: {self.dG_solv:14.8f} kcal/mol")
                    print(f"                          {self.dG_solv/627.5094740631:20.14f} Eh\n")

                return self.h, self.c, self.dG_solv
            
            gamma_old = gamma_new
            last_error = oz_rms
        
        # Not converged - but return last iteration for analysis
        if verbose:
            print("-"*100)
            print("\n" + "="*100)
            print(" "*28 + "X CONVERGENCE NOT ACHIEVED")
            print("="*100)
            print(f"   Iterations reached   : {max_iter}")
            print(f"   Final error          : {oz_rms:.8e}")
            print(f"   Tolerance            : {tol:.8e}")
            print("="*100)
            print("   Returning LAST ITERATION values for analysis")
            print("="*100 + "\n")
        
        # Store last iteration values before raising
        self.gamma = gamma_old
        self.c = self.closure.apply(self.gamma)
        self.h = self.gamma + self.c
        if use_wigner:
            if np.iscomplexobj(self.gamma):
                self.gamma = np.real_if_close(self.gamma, tol=1000)
                if np.iscomplexobj(self.gamma):
                    self.gamma = self.gamma.real
            if np.iscomplexobj(self.c):
                self.c = np.real_if_close(self.c, tol=1000)
                if np.iscomplexobj(self.c):
                    self.c = self.c.real
            if np.iscomplexobj(self.h):
                self.h = np.real_if_close(self.h, tol=1000)
                if np.iscomplexobj(self.h):
                    self.h = self.h.real
        self.h = self._enforce_g_floor(self.h)
        self.wigner_history = wigner_history if use_wigner else None
        
        # Try to compute dG_solv (may fail if values are extreme)
        try:
            self.dG_solv = compute_dG_solv(
                self.closure.name,
                self.h,
                self.c,
                self.rho,
                self.dV,
                py_compressibility=self.py_compressibility,
                temperature_K=self.temperature_K,
            )
        except:
            self.dG_solv = np.nan
        
        raise RuntimeError(f"Failed to converge after {max_iter} iterations")
    
    def _compute_diagnostics(self, gamma_new, c):
        """Compute diagnostic values for printing."""
        h_trial = gamma_new + c
        if np.iscomplexobj(h_trial):
            h_trial = np.real_if_close(h_trial, tol=1000)
            if np.iscomplexobj(h_trial):
                h_trial = h_trial.real
        h_max = float(np.max(np.abs(h_trial)))
        c_max = float(np.max(np.abs(c)))
        g_min = float(np.min(1.0 + h_trial))
        return h_max, c_max, g_min
    
    def _print_header(self, max_iter, tol, print_every):
        """Print solver information (called once at start)."""
        # Get strategy parameters
        strategy_params = ""
        if hasattr(self.strategy, 'mixing'):
            strategy_params = f" (mixing={self.strategy.mixing:.3f})"
        elif hasattr(self.strategy, 'depth'):
            strategy_params = f" (depth={self.strategy.depth})"
        elif hasattr(self.strategy, 'alpha'):
            strategy_params = f" (alpha={self.strategy.alpha:.3f})"
        
        print("\n" + "="*100)
        print(" "*25 + "MOZ SOLVER (Modular Architecture)")
        print("="*100)
        
        print("\nSYSTEM PARAMETERS:")
        print(f"   Grid dimensions      : {self.u.shape}")
        if self.u.ndim == 4:
            n_orient = self.u.shape[0]
            print(f"   Orientations         : {n_orient}")

        if self.grid_type in {"layered_cavity", "qc_grid"}:
            print(f"   Grid type            : {self.grid_type} (NUFFT)")
            print(f"   Points               : {self.x_nu.shape[0]:,}")
            print(f"   NUFFT modes          : {self.nufft_shape} (eps={self.nufft_eps:g})")
            print(f"   Volume sum (ΣdV)     : {self.dV_sum:.6f} bohr^3")
        else:
            print(f"   Grid spacing (dx)    : {self.dx:.6f} bohr")
            print(f"   Volume element (dV)  : {float(self.dV):.6f} bohr^3")
        
        print("\nPOTENTIAL STATISTICS:")
        print(f"   u(r) min             : {np.min(self.u):.8f} Hartree")
        print(f"   u(r) max             : {np.max(self.u):.8f} Hartree")
        print(f"   u(r) mean            : {np.mean(self.u):.8f} Hartree")
        neg_beta_u = -self.beta * self.u
        print(f"   -beta*u min          : {np.min(neg_beta_u):.6f}")
        print(f"   -beta*u max          : {np.max(neg_beta_u):.6f}")
        
        print("\nSOLVER CONFIGURATION:")
        print(f"   Closure relation     : {self.closure.name}")
        print(f"   Iteration strategy   : {self.strategy.name}{strategy_params}")
        print(f"   FFT backend          : {self.fft_backend}")
        
        print("\nCONVERGENCE SETTINGS:")
        print(f"   Tolerance            : {tol:.2e}")
        print(f"   Max iterations       : {max_iter}")
        print(f"   Print frequency      : every {print_every} iteration(s)")
        
        print("\nNUMERICAL SAFEGUARDS:")
        print(f"   Minimum g(r)         : {self.g_min:.2e}")
    
    def _print_system(self):
        """Print current system state (density, temperature)."""
        print("\n" + "="*100)
        print("CURRENT SYSTEM STATE:")
        print(f"   Number density (rho) : {self.rho:.8f} bohr^-3")
        print(f"   Temperature          : {1.0/(self.beta * 3.166811563e-6):.2f} K")
        print(f"   Beta (1/kT)          : {self.beta:.2f} Hartree^-1")
        print("="*100)
        print(f" {'Iter':>6s}  {'oz_rms':>11s}  {'rmsd_dg':>11s}  {'cl_res':>11s}  {'h_max':>10s}  {'c_max':>10s}  {'g_min':>10s}  {'time (s)':>8s}")
        print("-"*100)
    
    def _print_progress(self, iteration, oz_rms, rmsd_dg, closure_residual, h_max, c_max, g_min, iter_time=None):
        """Print iteration progress."""
        # Auto-switch to exponential format if values > 1000
        h_max_str = f"{h_max:10.6f}" if abs(h_max) < 1e2 else f"{h_max:10.2e}"
        c_max_str = f"{c_max:10.6f}" if abs(c_max) < 1e2 else f"{c_max:10.2e}"
        g_min_str = f"{g_min:10.6f}" if abs(g_min) < 1e2 else f"{g_min:10.2e}"
        
        time_str = f"{iter_time:8.1f}" if iter_time is not None else f"{'---':>8s}"
        
        print(f" {iteration:6d}  {oz_rms:11.4e}  {rmsd_dg:11.4e}  {closure_residual:11.4e}  "
              f"{h_max_str}  {c_max_str}  {g_min_str}  {time_str}")
    
    def _print_converged(self, iteration, error, tol):
        """Print convergence message."""
        print("="*100)
        print(" "*30 + "CONVERGENCE ACHIEVED")
        print("-"*100)
        print(f"   Iterations           : {iteration}")
        print(f"   Final error          : {error:.8e}")
        print(f"   Tolerance            : {tol:.8e}")
        print("-"*100 + "\n")
