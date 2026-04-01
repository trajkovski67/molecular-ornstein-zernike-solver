"""
Iteration Strategies for Integral Equation Solvers

Provides different mixing and acceleration strategies for fixed-point iteration.

References:
    - Walker & Ni, SIAM J. Numer. Anal. 49, 1715 (2011) - Anderson Acceleration
    - Pulay, Chem. Phys. Lett. 73, 393 (1980) - DIIS
"""

import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from scipy.sparse.linalg import gmres, lgmres, LinearOperator

from .closures import create_closure

try:
    import cupy as cp
    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False
    cp = None


class IterationStrategy(ABC):
    """
    Abstract base class for iteration strategies.
    
    Defines how to update gamma_new from gamma_old and gamma_trial.
    """
    
    @abstractmethod
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        """
        Compute updated gamma from old value and trial value.
        
        Parameters
        ----------
        gamma_old : ndarray or cupy.ndarray
            Previous iterate
        gamma_trial : ndarray or cupy.ndarray
            New trial iterate from OZ equation
        iteration : int
            Current iteration number
        **kwargs : dict
            Additional strategy-specific parameters
        
        Returns
        -------
        gamma_new : ndarray or cupy.ndarray
            Updated iterate
        """
        pass
    
    @abstractmethod
    def reset(self):
        """Reset internal state (history, etc.)."""
        pass
    
    @property
    @abstractmethod
    def name(self):
        """Return strategy name."""
        pass


class SimpleMixing(IterationStrategy):
    """
    Simple linear mixing (damping).

    gamma_new = alpha * gamma_trial + (1 - alpha) * gamma_old

    Stable but slow convergence. Good for difficult systems.
    """

    def __init__(self, mixing=0.5, **_kwargs):
        """
        Parameters
        ----------
        mixing : float
            Mixing parameter in [0, 1]. Lower = more stable, slower.

        Notes
        -----
        Additional keyword arguments are accepted for API compatibility with
        other strategies (e.g., ``depth``) but are ignored because simple
        mixing does not use them.
        """
        self.mixing = mixing
    
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        alpha = kwargs.get('mixing', self.mixing)
        return alpha * gamma_trial + (1.0 - alpha) * gamma_old
    
    def reset(self):
        pass  # No internal state
    
    @property
    def name(self):
        return f"SimpleMixing(α={self.mixing})"


class AndersonAcceleration(IterationStrategy):
    """
    Anderson acceleration (Type-I mixing).
    
    Extrapolates from previous residuals to accelerate convergence.
    Often 2-10x faster than simple mixing.
    
    References:
        - Anderson, J. ACM 12, 547 (1965)
        - Walker & Ni, SIAM J. Numer. Anal. 49, 1715 (2011)
    """
    
    def __init__(self, depth=5, mixing=0.5, min_iter=2):
        """
        Parameters
        ----------
        depth : int
            Number of previous iterates to use (memory depth)
        mixing : float
            Fallback mixing parameter for early iterations
        min_iter : int
            Minimum iteration before using acceleration
        """
        self.depth = depth
        self.mixing = mixing
        self.min_iter = min_iter
        
        # History storage
        self.gamma_history = []
        self.residual_history = []
    
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        # Compute residual
        residual = gamma_trial - gamma_old
        
        # Store history
        self.gamma_history.append(gamma_old.copy())
        self.residual_history.append(residual.copy())
        
        # Keep only last 'depth' iterations
        if len(self.gamma_history) > self.depth:
            self.gamma_history.pop(0)
            self.residual_history.pop(0)
        
        # Use Anderson if enough history
        if iteration >= self.min_iter and len(self.gamma_history) >= 2:
            gamma_new = self._anderson_extrapolation()
        else:
            # Fallback to simple mixing
            gamma_new = self.mixing * gamma_trial + (1.0 - self.mixing) * gamma_old
        
        return gamma_new
    
    def _anderson_extrapolation(self):
        """Perform Anderson extrapolation from history."""
        m = len(self.residual_history) - 1
        if m == 0:
            return self.gamma_history[-1] + self.residual_history[-1]
        
        # Detect array type (numpy vs cupy)
        xp = np
        if HAVE_CUPY and isinstance(self.residual_history[0], cp.ndarray):
            xp = cp
        
        # Build residual difference matrix using vectorized operations
        F = xp.stack([f.flatten() for f in self.residual_history], axis=1)
        dF = F[:, 1:] - F[:, :-1]
        
        # Solve least-squares: min ||dF @ theta||^2
        try:
            theta, _, _, _ = xp.linalg.lstsq(dF, F[:, -1], rcond=None)
        except (xp.linalg.LinAlgError, np.linalg.LinAlgError):
            # Singular matrix, fallback
            return self.gamma_history[-1] + self.residual_history[-1]
        
        # Compute extrapolated solution
        gamma_new = (1.0 - xp.sum(theta)) * self.gamma_history[-1].flatten()
        for i in range(m):
            gamma_new += theta[i] * self.gamma_history[i].flatten()
        
        return gamma_new.reshape(self.gamma_history[-1].shape)
    
    def reset(self):
        self.gamma_history = []
        self.residual_history = []
    
    @property
    def name(self):
        return f"Anderson(depth={self.depth})"


class DIISAcceleration(IterationStrategy):
    """
    Direct Inversion of Iterative Subspace (DIIS) - Optimized.
    
    Widely used in quantum chemistry (Pulay mixing).
    Similar to Anderson but with different linear combination.
    
    Improvements:
    - Incremental error matrix updates (no full recomputation)
    - Tikhonov regularization for numerical stability
    - Memory-efficient storage
    - Robust linear solve with fallback
    
    References:
        - Pulay, Chem. Phys. Lett. 73, 393 (1980)
        - Kudin et al., Chem. Phys. Lett. 283, 61 (1998)
    """
    
    def __init__(self, depth=8, mixing=0.5, min_iter=2, regularization=1e-8):
        """
        Parameters
        ----------
        depth : int
            DIIS subspace size (typically 5-10)
        mixing : float
            Fallback mixing for early iterations
        min_iter : int
            Minimum iteration before using DIIS
        regularization : float
            Tikhonov regularization parameter for stability
        """
        self.depth = depth
        self.mixing = mixing
        self.min_iter = min_iter
        self.regularization = regularization
        
        self.gamma_history = []
        self.error_history = []
        # Store error matrix incrementally
        self.B_matrix = None
    
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        error = gamma_trial - gamma_old
        
        # Add to history
        self.gamma_history.append(gamma_trial.copy())
        self.error_history.append(error.copy())
        
        # Maintain fixed depth
        if len(self.gamma_history) > self.depth:
            self.gamma_history.pop(0)
            self.error_history.pop(0)
            self.B_matrix = None  # Force rebuild after pop
        
        # Use DIIS if enough history
        if iteration >= self.min_iter and len(self.gamma_history) >= 2:
            gamma_new = self._diis_extrapolation_optimized()
            if gamma_new is None:
                # Fallback to simple mixing
                gamma_new = self.mixing * gamma_trial + (1.0 - self.mixing) * gamma_old
        else:
            gamma_new = self.mixing * gamma_trial + (1.0 - self.mixing) * gamma_old
        
        return gamma_new
    
    def _diis_extrapolation_optimized(self):
        """Optimized DIIS extrapolation with incremental updates."""
        m = len(self.error_history)
        
        xp = np
        if HAVE_CUPY and isinstance(self.error_history[0], cp.ndarray):
            xp = cp
        
        # Build or update error matrix incrementally
        if self.B_matrix is None or self.B_matrix.shape[0] != m + 1:
            # Need to rebuild from scratch
            self.B_matrix = self._build_error_matrix(xp)
        
        # Right-hand side
        rhs = xp.zeros(m + 1)
        rhs[m] = -1.0
        
        # Solve with regularization and error handling
        try:
            # Add Tikhonov regularization to diagonal (except constraint row/col)
            B_reg = self.B_matrix.copy()
            B_reg[:m, :m] += self.regularization * xp.eye(m)
            
            coeff = xp.linalg.solve(B_reg, rhs)
            
            # Check for reasonable coefficients
            if not xp.isfinite(coeff).all() or float(xp.abs(coeff).max()) > 1e6:
                return None  # Fallback to simple mixing
            
        except (xp.linalg.LinAlgError, np.linalg.LinAlgError):
            return None  # Fallback to simple mixing
        
        # Linear combination using optimized einsum
        try:
            gamma_new = xp.einsum('i,i...->...', coeff[:m], 
                                  xp.array(self.gamma_history))
        except (ValueError, TypeError):
            # Fallback to explicit loop if einsum fails
            gamma_new = xp.zeros_like(self.gamma_history[0])
            for i in range(m):
                gamma_new += coeff[i] * self.gamma_history[i]
        
        return gamma_new
    
    def _build_error_matrix(self, xp):
        """Build error matrix efficiently."""
        m = len(self.error_history)
        B = xp.zeros((m + 1, m + 1))
        
        # Flatten errors once
        errors_flat = [e.ravel() for e in self.error_history]
        
        # Compute inner products efficiently
        for i in range(m):
            for j in range(i, m):
                B[i, j] = float(xp.dot(errors_flat[i], errors_flat[j]))
                if i != j:
                    B[j, i] = B[i, j]  # Symmetric
        
        # DIIS constraint
        B[m, :m] = -1.0
        B[:m, m] = -1.0
        B[m, m] = 0.0
        
        return B
    
    def reset(self):
        self.gamma_history = []
        self.error_history = []
        self.B_matrix = None
    
    @property
    def name(self):
        return f"DIIS(depth={self.depth}, reg={self.regularization:.1e})"


class AdaptiveMixing(IterationStrategy):
    """
    Adaptive mixing parameter based on convergence behavior.
    
    Increases mixing when converging well, decreases when oscillating.
    """
    
    def __init__(self, mixing_init=0.3, mixing_min=0.1, mixing_max=0.8):
        """
        Parameters
        ----------
        mixing_init : float
            Initial mixing parameter
        mixing_min : float
            Minimum allowed mixing
        mixing_max : float
            Maximum allowed mixing
        """
        self.mixing = mixing_init
        self.mixing_min = mixing_min
        self.mixing_max = mixing_max
        self.prev_error = None
    
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        # Compute current error
        xp = np
        if HAVE_CUPY and isinstance(gamma_trial, cp.ndarray):
            xp = cp
        
        error = float(xp.sqrt(xp.sum((gamma_trial - gamma_old)**2)))
        
        # Adapt mixing based on error trend
        if self.prev_error is not None:
            if error < self.prev_error:
                # Converging well, increase mixing (be more aggressive)
                self.mixing = min(self.mixing * 1.05, self.mixing_max)
            else:
                # Diverging or oscillating, decrease mixing (be more conservative)
                self.mixing = max(self.mixing * 0.8, self.mixing_min)
        
        self.prev_error = error
        
        # Apply mixing
        gamma_new = self.mixing * gamma_trial + (1.0 - self.mixing) * gamma_old
        
        return gamma_new
    
    def reset(self):
        self.prev_error = None
    
    @property
    def name(self):
        return f"Adaptive(α={self.mixing:.3f})"


class NgAcceleration(IterationStrategy):
    """
    Ng's acceleration method (1974) for integral equation solvers.
    
    Uses information from multiple previous iterations to compute an optimal
    linear combination that minimizes the predicted residual. Particularly
    effective for Ornstein-Zernike equations.
    
    The method solves a least-squares problem to find coefficients α_i that
    minimize ||d_0 + Σ α_i d_{0,i}||² where d_n = g_n - f_n is the residual.
    
    References:
        - K.C. Ng, J. Chem. Phys. 61, 2680 (1974)
        - Gillan, Mol. Phys. 38, 1781 (1979)
    """
    
    def __init__(self, depth=5, bootstrap_mixing=0.3, min_iter=1):
        """
        Parameters
        ----------
        depth : int
            Number of stages (history depth), typically 3-10
        bootstrap_mixing : float
            Simple mixing parameter for bootstrap phase
        min_iter : int
            Minimum iteration before using Ng acceleration
        """
        self.depth = depth
        self.bootstrap_mixing = bootstrap_mixing
        self.min_iter = min_iter
        
        # History storage
        self.g_history = []  # Outputs g_n = T(f_n)
        self.f_history = []  # Inputs f_n
        self.bootstrap_complete = False
    
    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        """
        Update using Ng's acceleration.
        
        Parameters
        ----------
        gamma_old : ndarray
            Previous input f_n (what we fed into the iteration)
        gamma_trial : ndarray
            Current output g_n (what we got from the iteration)
        iteration : int
            Current iteration number
        
        Returns
        -------
        gamma_new : ndarray
            Next input f_{n+1}
        """
        # Detect array type
        xp = np
        if HAVE_CUPY and isinstance(gamma_trial, cp.ndarray):
            xp = cp
        
        # Store current iteration
        self.f_history.append(gamma_old.copy())
        self.g_history.append(gamma_trial.copy())
        
        # Keep only last (depth + 1) iterations
        if len(self.g_history) > self.depth + 1:
            self.g_history.pop(0)
            self.f_history.pop(0)
        
        # Bootstrap phase: use simple mixing until we have enough history
        if iteration < self.min_iter or len(self.g_history) < 2:
            gamma_new = (self.bootstrap_mixing * gamma_trial + 
                        (1.0 - self.bootstrap_mixing) * gamma_old)
            return gamma_new
        
        # Ng acceleration phase
        try:
            gamma_new = self._ng_extrapolation(xp)
        except Exception as e:
            # Fallback to simple mixing if Ng fails
            print(f"  [Ng acceleration failed: {e}, using simple mixing]")
            gamma_new = (self.bootstrap_mixing * gamma_trial + 
                        (1.0 - self.bootstrap_mixing) * gamma_old)
        
        return gamma_new
    
    def _ng_extrapolation(self, xp):
        """
        Perform Ng extrapolation from history.
        
        Algorithm:
        1. Compute residuals d_n = g_n - f_n
        2. Compute relative residuals d_{0,i} = d_0 - d_i
        3. Solve least-squares: A α = b where A_ij = ⟨d_{0,i}, d_{0,j}⟩
        4. Construct: f_new = (1 - Σα_i) g_0 + Σ α_i g_i
        """
        N_stages = len(self.g_history) - 1  # Number of stages to use
        
        # Flatten arrays for inner products
        g_flat = [g.flatten() for g in self.g_history]
        f_flat = [f.flatten() for f in self.f_history]
        
        # Compute residuals: d_n = g_n - f_n
        d_flat = [g_flat[i] - f_flat[i] for i in range(len(g_flat))]
        
        # Compute relative residuals: d_{0,i} = d_0 - d_i
        d0n_flat = [d_flat[0] - d_flat[i+1] for i in range(N_stages)]
        
        # Build matrix A and vector b for least-squares problem
        # A_ij = ⟨d_{0,i}, d_{0,j}⟩
        # b_i = ⟨d_0, d_{0,i}⟩
        A = xp.zeros((N_stages, N_stages))
        b = xp.zeros(N_stages)
        
        for i in range(N_stages):
            # Inner products (simple dot product approximation)
            b[i] = xp.dot(d_flat[0], d0n_flat[i])
            for j in range(i, N_stages):
                A_ij = xp.dot(d0n_flat[i], d0n_flat[j])
                A[i, j] = A_ij
                A[j, i] = A_ij  # Symmetric
        
        # Solve for coefficients: A α = b
        try:
            if xp == np:
                # Add regularization for numerical stability
                alpha = xp.linalg.solve(A + 1e-10 * xp.eye(N_stages), b)
            else:
                alpha = xp.linalg.solve(A + 1e-10 * xp.eye(N_stages), b)
        except (xp.linalg.LinAlgError, np.linalg.LinAlgError):
            # If singular, use pseudo-inverse
            alpha = xp.linalg.lstsq(A, b, rcond=1e-10)[0]
        
        # Construct next input: f_new = (1 - Σα_i) g_0 + Σ α_i g_i
        # Or equivalently: f_new = g_0 + Σ α_i (g_i - g_0)
        gamma_new = (1.0 - xp.sum(alpha)) * g_flat[0]
        for i in range(N_stages):
            gamma_new += alpha[i] * g_flat[i + 1]
        
        # Reshape to original shape
        return gamma_new.reshape(self.g_history[0].shape)
    
    def reset(self):
        self.g_history = []
        self.f_history = []
        self.bootstrap_complete = False
    
    @property
    def name(self):
        return f"Ng(depth={self.depth})"


class NewtonStrategy(IterationStrategy):
    """
    Newton-Krylov strategy for OZ iterations in terms of c(r).

    Solves J(c) s = -F(c) with a matrix-free GMRES solve, where
        F(c) = c - beta*u - h(c) + ln(1 + h(c)),
    and h(c) = FFT^{-1}( c_k / (1 - rho*c_k) ).
    """

    def __init__(
        self,
        alpha=1.0,
        gmres_tol=1e-6,
        gmres_maxiter=50,
        gmres_restart=None,
        use_preconditioner=False,
    ):
        self.alpha = float(alpha)
        self.gmres_tol = float(gmres_tol)
        self.gmres_maxiter = int(gmres_maxiter)
        self.gmres_restart = gmres_restart
        self.use_preconditioner = bool(use_preconditioner)
        self._closure = None

    def reset(self):
        self._closure = None

    @property
    def name(self):
        return "Newton"

    @staticmethod
    def _weight_sqrt(solver):
        eps_w = 1e-30
        w = solver.dV_weights
        wsqrt = np.sqrt(np.maximum(w, eps_w))
        winvsqrt = 1.0 / wsqrt
        return wsqrt, winvsqrt

    def _ensure_setup(self, solver):
        if self._closure is None:
            self._closure = create_closure(
                solver.closure.name, solver.neg_beta_u, solver.exp_cap
            )

    @staticmethod
    def _weighted_mean(arr, weights, weight_sum):
        return float(np.sum(arr * weights) / weight_sum)

    def _forward(self, solver, arr):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            arr_mean = self._weighted_mean(arr, solver.dV_weights, solver.dV_sum)
            arr = arr - arr_mean
            return solver._nufft_forward(arr)
        return solver._fft_3d(arr)

    def _inverse(self, solver, arr_k):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            return solver._nufft_inverse(arr_k)
        return solver._ifft_3d(arr_k)

    def _h_from_c(self, solver, c):
        c_k = self._forward(solver, c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        h_k = c_k / denom_safe
        return self._inverse(solver, h_k)

    def _delta_h_from_delta_c(self, solver, c_k, delta_c):
        delta_c_k = self._forward(solver, delta_c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        delta_h_k = delta_c_k / (denom_safe ** 2)
        return self._inverse(solver, delta_h_k)

    def _build_preconditioner(self, solver, c_k, shape, jacobian_scale=1.0):
        """
        Spectral (k-space) diagonal preconditioner for the Newton–Krylov Jacobian.

        This is a *regularized* mean-field approximation:
            J_k ≈ 1 - gbar * (1 - rho*c_k)^(-2)

        Improvements vs. a naive implementation:
          - gbar computed using ONLY unclipped HNC points (h > -1)
          - regularized inversion of J_k to avoid huge amplification when J_k ~ 0
          - optional damping toward identity to improve robustness (theta)
          - optional cap on |invJk| to prevent pathological modes from dominating

        Returns
        -------
        scipy.sparse.linalg.LinearOperator or None
        """
        if not self.use_preconditioner:
            return None

        import numpy as np
        from scipy.sparse.linalg import LinearOperator

        eps = 1e-12

        rho = solver.rho
        denom = 1.0 - rho * c_k
        denom_safe = np.where(np.abs(denom) < eps, eps + 0.0j, denom)

        # h = IFFT( c_k / (1 - rho c_k) )
        h_k = c_k / denom_safe
        h = self._inverse(solver, h_k)

        # HNC "safe" clamp for log(1+h) derivative handling
        h_safe = np.maximum(h, -1.0 + eps)

        # derivative factor used in Newton Jacobian: d/dh log(1+h) = 1/(1+h)
        # in clipped region (h <= -1), treat as excluded
        mask = (h > (-1.0 + eps))

        # g(r) factor appearing in Jacobian action: jac_h = h/(1+h)
        g = h / (1.0 + h_safe)

        # Compute mean gbar using only unclipped points
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            w = solver.dV_weights
            w_masked = w[mask]
            if w_masked.size == 0 or float(np.sum(w_masked)) <= 0.0:
                gbar = 0.0
            else:
                gbar = float(np.sum(g[mask] * w_masked) / np.sum(w_masked))
        else:
            g_masked = g[mask]
            gbar = float(np.mean(g_masked)) if g_masked.size > 0 else 0.0

        # Mean-field spectral diagonal of Jacobian
        K2 = 1.0 / (denom_safe ** 2)   # (1 - rho c_k)^(-2)
        Jk = 1.0 - gbar * K2

        # Optional external scaling (keep for API compatibility)
        if jacobian_scale is not None:
            Jk = Jk / float(jacobian_scale)

        # ---- Regularize inversion to avoid inv(Jk) blowing up ----
        # Tune these if needed:
        Jmin = 1e-2        # below this |Jk|, do not invert (use identity instead)
        inv_cap = 50.0     # cap |invJk| to prevent a few modes dominating GMRES
        theta = 0.5        # damping toward identity: invJk <- (1-theta) + theta*invJk

        absJ = np.abs(Jk)
        invJk = np.empty_like(Jk)

        # For "good" modes, invert
        good = absJ >= Jmin
        invJk[good] = 1.0 / Jk[good]

        # For bad/near-singular modes, fall back to identity (no preconditioning)
        invJk[~good] = 1.0 + 0.0j

        # Cap magnitude of the inverse (robustness)
        mag = np.abs(invJk)
        too_big = mag > inv_cap
        if np.any(too_big):
            invJk[too_big] *= (inv_cap / (mag[too_big] + 1e-30))

        # Damping toward identity
        invJk = (1.0 - theta) * (1.0 + 0.0j) + theta * invJk

        # ---- LinearOperator applying M^{-1} in real space via FFT/NUFFT ----
        def matvec(v):
            v = np.asarray(v, dtype=np.float64).reshape(shape)
            v_k = self._forward(solver, v)
            v_k *= invJk
            out = self._inverse(solver, v_k)
            return np.asarray(out, dtype=np.float64).reshape(-1)

        n = int(np.prod(shape))
        return LinearOperator((n, n), matvec=matvec, dtype=np.float64)

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        solver = kwargs.get("solver")
        if solver is None:
            raise ValueError("newton strategy requires solver context")

        self._ensure_setup(solver)

        c = self._closure.apply(gamma_old)
        h = self._h_from_c(solver, c)
        h_safe = np.maximum(h, -1.0 + 1e-12)
        f_c = c - solver.neg_beta_u - h + np.log1p(h_safe)

        c_k = self._forward(solver, c)
        shape = c.shape

        def pack(x):
            return np.asarray(x, dtype=np.float64).reshape(-1)

        def unpack(v):
            return np.asarray(v, dtype=np.float64).reshape(shape)
        # Precompute the closure factor once per Newton iteration.
        jac_h = h / (1.0 + h_safe)

        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            delta_c = unpack(v)
            delta_h = self._delta_h_from_delta_c(solver, c_k, delta_c)
            # Matrix-free Jacobian action: delta_c - (h/(1+h)) * delta_h.
            return pack(delta_c - jac_h * delta_h)

        A = LinearOperator((c.size, c.size), matvec=matvec, dtype=np.float64)
        #preconditioner = self._build_preconditioner(solver, c_k, shape)
        jacobian_scale = 1.0 / max(1e-6, 1.0 - float(np.mean(jac_h)))
        preconditioner = self._build_preconditioner(
            solver,
            c_k,
            shape,
            jacobian_scale=jacobian_scale,
        )
        gmres_iter = {"count": 0}

        def gmres_callback(residual_norm):
            gmres_iter["count"] += 1
            if kwargs.get("verbose", False):
                print(
                    f"    [GMRES-Newton {iteration:02d}.{gmres_iter['count']:03d}] "
                    f"||r|| = {residual_norm:.6e}"
                )

        b = -pack(f_c)
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            wsqrt, winvsqrt = self._weight_sqrt(solver)

            def matvec_weighted(v):
                v = np.asarray(v, dtype=np.float64).reshape(shape)
                x = winvsqrt * v
                ax = A @ x.reshape(-1)
                ax = np.asarray(ax, dtype=np.float64).reshape(shape)
                return (wsqrt * ax).reshape(-1)

            A_weighted = LinearOperator(
                (c.size, c.size), matvec=matvec_weighted, dtype=np.float64
            )
            b_weighted = (wsqrt * unpack(b)).reshape(-1)

            if preconditioner is None:
                M_weighted = None
            else:
                def matvec_precond(v):
                    v = np.asarray(v, dtype=np.float64).reshape(shape)
                    x = winvsqrt * v
                    mx = preconditioner @ x.reshape(-1)
                    mx = np.asarray(mx, dtype=np.float64).reshape(shape)
                    return (wsqrt * mx).reshape(-1)

                M_weighted = LinearOperator(
                    (c.size, c.size), matvec=matvec_precond, dtype=np.float64
                )

            y, info = gmres(
                A_weighted,
                b_weighted,
                atol=0.0,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=M_weighted,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
            s_c = (winvsqrt * unpack(y)).reshape(-1)
        else:
            s_c, info = gmres(
                A,
                b,
                atol=0.0,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=preconditioner,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
        if info != 0 and kwargs.get("verbose", False):
            print(f"  [GMRES-Newton warning] info={info} (using best-effort solution)")

        c_new = c + self.alpha * unpack(s_c)
        gamma_k = solver._solve_oz_kspace(self._forward(solver, c_new))
        gamma_new = self._inverse(solver, gamma_k)
        return gamma_new


class NewtonGammaStrategy(IterationStrategy):
    """
    Newton-Krylov strategy for OZ iterations in terms of gamma(r).

    Solves J(gamma) s = -R(gamma) with a matrix-free GMRES solve, where
        R(gamma) = T(gamma) - gamma,
        c(gamma) = exp(-beta*u + gamma) - 1 - gamma,
        h_OZ(c)  = FFT^{-1}( c_k / (1 - rho*c_k) ),
        T(gamma) = h_OZ(c) - c.
    """

    def __init__(
        self,
        alpha=1.0,
        gmres_tol=1e-6,
        gmres_maxiter=50,
        gmres_restart=50,
        use_preconditioner=False,
    ):
        self.alpha = float(alpha)
        self.gmres_tol = float(gmres_tol)
        self.gmres_maxiter = int(gmres_maxiter)
        self.gmres_restart = gmres_restart
        self.use_preconditioner = bool(use_preconditioner)

    def reset(self):
        return None

    @property
    def name(self):
        return "Newton-Gamma"

    @staticmethod
    def _weight_sqrt(solver):
        eps_w = 1e-30
        w = solver.dV_weights
        wsqrt = np.sqrt(np.maximum(w, eps_w))
        winvsqrt = 1.0 / wsqrt
        return wsqrt, winvsqrt

    @staticmethod
    def _weighted_mean(arr, weights, weight_sum):
        return float(np.sum(arr * weights) / weight_sum)

    def _forward(self, solver, arr):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            arr_mean = self._weighted_mean(arr, solver.dV_weights, solver.dV_sum)
            arr = arr - arr_mean
            return solver._nufft_forward(arr)
        return solver._fft_3d(arr)

    def _inverse(self, solver, arr_k):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            return solver._nufft_inverse(arr_k)
        return solver._ifft_3d(arr_k)

    def _c_from_gamma(self, solver, gamma):
        exp_cap = getattr(solver, "exp_cap", 30.0)
        exponent = np.clip(solver.neg_beta_u + gamma, -exp_cap, exp_cap)
        return np.exp(exponent) - 1.0 - gamma

    def _h_oz_from_c(self, solver, c, c_k=None):
        if c_k is None:
            c_k = self._forward(solver, c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        h_k = c_k / denom_safe
        return self._inverse(solver, h_k)

    def _build_preconditioner(self, solver, c_k, shape, h, scale):
        if not self.use_preconditioner:
            return None

        g = 1.0 + h
        gmin = getattr(solver, "g_min", 1e-12)
        mask = g > gmin
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            w = solver.dV_weights
            w_masked = w[mask]
            weight_sum = float(np.sum(w_masked))
            if w_masked.size == 0 or weight_sum <= 0.0:
                hbar = 0.0
            else:
                hbar = float(np.sum(h[mask] * w_masked) / weight_sum)
        else:
            if np.any(mask):
                hbar = float(np.mean(h[mask]))
            else:
                hbar = 0.0

        eps = 1e-12
        denom = 1.0 - solver.rho * c_k
        denom_safe = np.where(np.abs(denom) < eps, eps + 0.0j, denom)
        k2 = 1.0 / (denom_safe ** 2)
        j_k = (hbar * k2) - hbar - 1.0

        Jmin = 1e-2
        inv_cap = 50.0
        theta = 0.7

        abs_j = np.abs(j_k)
        inv_j = np.empty_like(j_k)
        good = abs_j >= Jmin
        inv_j[good] = 1.0 / j_k[good]
        inv_j[~good] = 1.0 + 0.0j

        mag = np.abs(inv_j)
        too_big = mag > inv_cap
        if np.any(too_big):
            inv_j[too_big] *= (inv_cap / (mag[too_big] + eps))

        inv_j = (1.0 - theta) * (1.0 + 0.0j) + theta * inv_j

        def matvec(v):
            v = np.asarray(v, dtype=np.float64).reshape(shape)
            v_k = self._forward(solver, v)
            v_k *= inv_j
            out = self._inverse(solver, v_k)
            return np.asarray(out, dtype=np.float64).reshape(-1)

        n = int(np.prod(shape))
        return LinearOperator((n, n), matvec=matvec, dtype=np.float64)

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        solver = kwargs.get("solver")
        if solver is None:
            raise ValueError("newton-gamma strategy requires solver context")

        c = self._c_from_gamma(solver, gamma_old)
        c_k = self._forward(solver, c)
        h_oz = self._h_oz_from_c(solver, c, c_k=c_k)
        residual = h_oz - c - gamma_old
        h = gamma_old + c
        shape = gamma_old.shape

        def pack(x):
            return np.asarray(x, dtype=np.float64).reshape(-1)

        def unpack(v):
            return np.asarray(v, dtype=np.float64).reshape(shape)

        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            delta_c = h * unpack(v)
            delta_c_k = self._forward(solver, delta_c)
            denom = 1.0 - solver.rho * c_k
            epsilon = 1e-12
            denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
            delta_h_k = delta_c_k / (denom_safe ** 2)
            delta_h = self._inverse(solver, delta_h_k)
            return pack(delta_h - delta_c - unpack(v))

        A = LinearOperator((gamma_old.size, gamma_old.size), matvec=matvec, dtype=np.float64)
        gmres_iter = {"count": 0}

        def gmres_callback(residual_norm):
            gmres_iter["count"] += 1
            if kwargs.get("verbose", False):
                print(
                    f"    [GMRES-NewtonGamma {iteration:02d}.{gmres_iter['count']:03d}] "
                    f"||r|| = {residual_norm:.6e}"
                )

        scale = 1.0 + abs(float(np.mean(h)))
        preconditioner = self._build_preconditioner(solver, c_k, shape, h, scale)

        b = -pack(residual)
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            wsqrt, winvsqrt = self._weight_sqrt(solver)

            def matvec_weighted(v):
                v = np.asarray(v, dtype=np.float64).reshape(shape)
                x = winvsqrt * v
                ax = A @ x.reshape(-1)
                ax = np.asarray(ax, dtype=np.float64).reshape(shape)
                return (wsqrt * ax).reshape(-1)

            A_weighted = LinearOperator(
                (gamma_old.size, gamma_old.size), matvec=matvec_weighted, dtype=np.float64
            )
            b_weighted = (wsqrt * unpack(b)).reshape(-1)

            if preconditioner is None:
                M_weighted = None
            else:
                def matvec_precond(v):
                    v = np.asarray(v, dtype=np.float64).reshape(shape)
                    x = winvsqrt * v
                    mx = preconditioner @ x.reshape(-1)
                    mx = np.asarray(mx, dtype=np.float64).reshape(shape)
                    return (wsqrt * mx).reshape(-1)

                M_weighted = LinearOperator(
                    (gamma_old.size, gamma_old.size), matvec=matvec_precond, dtype=np.float64
                )

            y, info = gmres(
                A_weighted,
                b_weighted,
                atol=0.0,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=M_weighted,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
            delta_gamma = (winvsqrt * unpack(y)).reshape(-1)
        else:
            delta_gamma, info = gmres(
                A,
                b,
                atol=0.0,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=preconditioner,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
        if info != 0 and kwargs.get("verbose", False):
            print(
                f"  [GMRES-NewtonGamma warning] info={info} (using best-effort solution)"
            )

        gamma_new = gamma_old + self.alpha * unpack(delta_gamma)
        return gamma_new


class NewtonGStrategy(IterationStrategy):
    """
    Newton-Krylov strategy for OZ iterations in terms of y(r) = log g(r).

    Solves J(y) s = -R(y) with a matrix-free GMRES solve, where
        g = exp(y), h = g - 1, c = h - y - beta*u,
        R(y) = h_OZ(c) - (exp(y) - 1).
    """

    def __init__(
        self,
        alpha=1.0,
        gmres_tol=1e-6,
        gmres_maxiter=50,
        gmres_restart=None,
        use_preconditioner=False,
    ):
        self.alpha = float(alpha)
        self.gmres_tol = float(gmres_tol)
        self.gmres_maxiter = int(gmres_maxiter)
        self.gmres_restart = gmres_restart
        self.use_preconditioner = bool(use_preconditioner)

    def reset(self):
        return None

    @property
    def name(self):
        return "Newton-g"

    @staticmethod
    def _weight_sqrt(solver):
        eps_w = 1e-30
        w = solver.dV_weights
        wsqrt = np.sqrt(np.maximum(w, eps_w))
        winvsqrt = 1.0 / wsqrt
        return wsqrt, winvsqrt

    @staticmethod
    def _weighted_mean(arr, weights, weight_sum):
        return float(np.sum(arr * weights) / weight_sum)

    def _forward(self, solver, arr):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            arr_mean = self._weighted_mean(arr, solver.dV_weights, solver.dV_sum)
            arr = arr - arr_mean
            return solver._nufft_forward(arr)
        return solver._fft_3d(arr)

    def _inverse(self, solver, arr_k):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            return solver._nufft_inverse(arr_k)
        return solver._ifft_3d(arr_k)

    def _h_oz_from_c(self, solver, c, c_k=None):
        if c_k is None:
            c_k = self._forward(solver, c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        h_k = c_k / denom_safe
        return self._inverse(solver, h_k)

    def _delta_h_from_delta_c(self, solver, c_k, delta_c):
        delta_c_k = self._forward(solver, delta_c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        delta_h_k = delta_c_k / (denom_safe ** 2)
        return self._inverse(solver, delta_h_k)

    def _build_preconditioner(self, solver, c_k, shape, scale):
        if not self.use_preconditioner:
            return None
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon + 0.0j, denom)
        m_inv_k = (denom_safe ** 2) / max(1e-12, scale)

        def matvec(v):
            v = np.asarray(v, dtype=np.float64).reshape(shape)
            v_k = self._forward(solver, v)
            v_k *= m_inv_k
            return np.asarray(self._inverse(solver, v_k), dtype=np.float64).reshape(-1)

        return LinearOperator((np.prod(shape), np.prod(shape)), matvec=matvec, dtype=np.float64)

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        solver = kwargs.get("solver")
        if solver is None:
            raise ValueError("newton-g strategy requires solver context")

        c0 = solver.closure.apply(gamma_old)
        h0 = gamma_old + c0
        g0 = 1.0 + h0
        g0_safe = np.maximum(g0, solver.g_min)
        y = np.log(g0_safe)

        exp_y = np.exp(y)
        h = exp_y - 1.0
        c = h - y - solver.beta * solver.u

        c_k = self._forward(solver, c)
        h_oz = self._h_oz_from_c(solver, c, c_k=c_k)
        residual = h_oz - h
        shape = y.shape

        def pack(x):
            return np.asarray(x, dtype=np.float64).reshape(-1)

        def unpack(v):
            return np.asarray(v, dtype=np.float64).reshape(shape)

        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            delta_c = (exp_y - 1.0) * unpack(v)
            delta_h = self._delta_h_from_delta_c(solver, c_k, delta_c)
            return pack(delta_h - exp_y * unpack(v))

        A = LinearOperator((y.size, y.size), matvec=matvec, dtype=np.float64)
        gmres_iter = {"count": 0}

        def gmres_callback(residual_norm):
            gmres_iter["count"] += 1
            if kwargs.get("verbose", False):
                print(
                    f"    [GMRES-Newtong {iteration:02d}.{gmres_iter['count']:03d}] "
                    f"||r|| = {residual_norm:.6e}"
                )

        scale = 1.0 + float(np.mean(exp_y))
        preconditioner = self._build_preconditioner(solver, c_k, shape, scale)

        b = -pack(residual)
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            wsqrt, winvsqrt = self._weight_sqrt(solver)

            def matvec_weighted(v):
                v = np.asarray(v, dtype=np.float64).reshape(shape)
                x = winvsqrt * v
                ax = A @ x.reshape(-1)
                ax = np.asarray(ax, dtype=np.float64).reshape(shape)
                return (wsqrt * ax).reshape(-1)

            A_weighted = LinearOperator((y.size, y.size), matvec=matvec_weighted, dtype=np.float64)
            b_weighted = (wsqrt * unpack(b)).reshape(-1)

            if preconditioner is None:
                M_weighted = None
            else:
                def matvec_precond(v):
                    v = np.asarray(v, dtype=np.float64).reshape(shape)
                    x = winvsqrt * v
                    mx = preconditioner @ x.reshape(-1)
                    mx = np.asarray(mx, dtype=np.float64).reshape(shape)
                    return (wsqrt * mx).reshape(-1)

                M_weighted = LinearOperator(
                    (y.size, y.size), matvec=matvec_precond, dtype=np.float64
                )

            y_sol, info = gmres(
                A_weighted,
                b_weighted,
                atol=1e-2,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=M_weighted,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
            delta_y = (winvsqrt * unpack(y_sol)).reshape(-1)
        else:
            delta_y, info = gmres(
                A,
                b,
                atol=1e-2,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                restart=self.gmres_restart,
                M=preconditioner,
                callback=gmres_callback,
                callback_type="pr_norm",
            )
        if info != 0 and kwargs.get("verbose", False):
            print(f"  [GMRES-Newtong warning] info={info} (using best-effort solution)")

        y_new = y + self.alpha * unpack(delta_y)
        g_new = np.exp(y_new)
        h_new = g_new - 1.0
        c_new = h_new - y_new - solver.beta * solver.u
        gamma_k = solver._solve_oz_kspace(self._forward(solver, c_new))
        gamma_new = self._inverse(solver, gamma_k)
        return gamma_new


class NewtonLStrategy(IterationStrategy):
    """
    Newton-Krylov strategy for OZ iterations in terms of c(r).

    Solves J(c) s = -F(c) with a matrix-free LGMRES solve, where
        F(c) = c - beta*u - h(c) + ln(1 + h(c)),
    and h(c) = FFT^{-1}( c_k / (1 - rho*c_k) ).
    """

    def __init__(
        self,
        alpha=1.0,
        gmres_tol=0.0,
        gmres_maxiter=50,
        inner_m=30,
        outer_k=10,
        use_preconditioner=True,
    ):
        self.alpha = float(alpha)
        self.gmres_tol = float(gmres_tol)
        self.gmres_maxiter = max(1, min(int(gmres_maxiter), 10))      
        self.inner_m = int(inner_m)
        self.outer_k = int(outer_k)
        self.use_preconditioner = bool(use_preconditioner)
        self._closure = None

    def reset(self):
        self._closure = None

    @property
    def name(self):
        return "Newton-L"

    @staticmethod
    def _weight_sqrt(solver):
        eps_w = 1e-30
        w = solver.dV_weights
        wsqrt = np.sqrt(np.maximum(w, eps_w))
        winvsqrt = 1.0 / wsqrt
        return wsqrt, winvsqrt

    def _ensure_setup(self, solver):
        if self._closure is None:
            self._closure = create_closure(
                solver.closure.name, solver.neg_beta_u, solver.exp_cap
            )

    @staticmethod
    def _weighted_mean(arr, weights, weight_sum):
        return float(np.sum(arr * weights) / weight_sum)

    def _forward(self, solver, arr):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            arr_mean = self._weighted_mean(arr, solver.dV_weights, solver.dV_sum)
            arr = arr - arr_mean
            return solver._nufft_forward(arr)
        return solver._fft_3d(arr)

    def _inverse(self, solver, arr_k):
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            return solver._nufft_inverse(arr_k)
        return solver._ifft_3d(arr_k)

    def _h_from_c(self, solver, c):
        c_k = self._forward(solver, c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        h_k = c_k / denom_safe
        return self._inverse(solver, h_k)

    def _delta_h_from_delta_c(self, solver, c_k, delta_c):
        delta_c_k = self._forward(solver, delta_c)
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon, denom)
        delta_h_k = delta_c_k / (denom_safe ** 2)
        return self._inverse(solver, delta_h_k)

    def _build_preconditioner(self, solver, c_k, shape,jacobian_scale=1.0):
        if not self.use_preconditioner:
            return None
        denom = 1.0 - solver.rho * c_k
        epsilon = 1e-12
        denom_safe = np.where(np.abs(denom) < epsilon, epsilon + 0.0j, denom)
        m_inv_k = (denom_safe ** 2)*jacobian_scale

        def matvec(v):
            v = np.asarray(v, dtype=np.float64).reshape(shape)
            v_k = self._forward(solver, v)
            v_k *= m_inv_k
            return np.asarray(self._inverse(solver, v_k), dtype=np.float64).reshape(-1)

        return LinearOperator((np.prod(shape), np.prod(shape)), matvec=matvec, dtype=np.float64)

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        solver = kwargs.get("solver")
        if solver is None:
            raise ValueError("newton-l strategy requires solver context")

        self._ensure_setup(solver)

        c = self._closure.apply(gamma_old)
        h = self._h_from_c(solver, c)
        h_safe = np.maximum(h, -1.0 + 1e-12)
        f_c = c - solver.neg_beta_u - h + np.log1p(h_safe)

        c_k = self._forward(solver, c)
        shape = c.shape

        def pack(x):
            return np.asarray(x, dtype=np.float64).reshape(-1)

        def unpack(v):
            return np.asarray(v, dtype=np.float64).reshape(shape)
        jac_h = h / (1.0 + h_safe)
        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            delta_c = unpack(v)
            delta_h = self._delta_h_from_delta_c(solver, c_k, delta_c)
            jac_h = h / (1.0 + h_safe)
            return pack(delta_c - jac_h * delta_h)
        
        A = LinearOperator((c.size, c.size), matvec=matvec, dtype=np.float64)
        #preconditioner = self._build_preconditioner(solver, c_k, shape)
        jacobian_scale = 1.0 / max(1e-6, 1.0 - float(np.mean(jac_h)))
        preconditioner = self._build_preconditioner(
            solver,
            c_k,
            shape,
            jacobian_scale=jacobian_scale,
        )
        gmres_iter = {"count": 0}

        def gmres_callback(xk):
            gmres_iter["count"] += 1
            if kwargs.get("verbose", False):
                b = -pack(f_c)
                resid = b - A @ xk
                resid_norm = float(np.linalg.norm(resid))
                print(
                    f"    [LGMRES-Newton {iteration:02d}.{gmres_iter['count']:03d}] "
                    f"||r|| = {resid_norm:.6e}"
                )
        b = -pack(f_c)
        if solver.grid_type in {"layered_cavity", "qc_grid"}:
            wsqrt, winvsqrt = self._weight_sqrt(solver)

            def matvec_weighted(v):
                v = np.asarray(v, dtype=np.float64).reshape(shape)
                x = winvsqrt * v
                ax = A @ x.reshape(-1)
                ax = np.asarray(ax, dtype=np.float64).reshape(shape)
                return (wsqrt * ax).reshape(-1)

            A_weighted = LinearOperator((c.size, c.size), matvec=matvec_weighted, dtype=np.float64)
            b_weighted = (wsqrt * unpack(b)).reshape(-1)

            if preconditioner is None:
                M_weighted = None
            else:
                def matvec_precond(v):
                    v = np.asarray(v, dtype=np.float64).reshape(shape)
                    x = winvsqrt * v
                    mx = preconditioner @ x.reshape(-1)
                    mx = np.asarray(mx, dtype=np.float64).reshape(shape)
                    return (wsqrt * mx).reshape(-1)

                M_weighted = LinearOperator(
                    (c.size, c.size), matvec=matvec_precond, dtype=np.float64
                )

            def gmres_callback_weighted(xk):
                gmres_iter["count"] += 1
                if kwargs.get("verbose", False):
                    resid = b_weighted - A_weighted @ xk
                    resid_norm = float(np.linalg.norm(resid))
                    print(
                        f"    [LGMRES-Newton {iteration:02d}.{gmres_iter['count']:03d}] "
                        f"||r|| = {resid_norm:.6e}"
                    )

            y_sol, info = lgmres(
                A_weighted,
                b_weighted,
                atol=1e-2,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                inner_m=self.inner_m,
                outer_k=self.outer_k,
                M=M_weighted,
                callback=gmres_callback_weighted,
            )
            s_c = (winvsqrt * unpack(y_sol)).reshape(-1)
        else:
            s_c, info = lgmres(
                A,
                b,
                atol=1e-2,
                rtol=self.gmres_tol,
                maxiter=self.gmres_maxiter,
                inner_m=self.inner_m,
                outer_k=self.outer_k,
                M=preconditioner,
                callback=gmres_callback,
            )
        if kwargs.get("verbose", False):
            if solver.grid_type in {"layered_cavity", "qc_grid"}:
                resid = b_weighted - A_weighted @ y_sol
                resid_norm = float(np.linalg.norm(resid))
                b_norm = float(np.linalg.norm(b_weighted))
            else:
                resid = b - A @ s_c
                resid_norm = float(np.linalg.norm(resid))
                b_norm = float(np.linalg.norm(b))
            rel = resid_norm / (b_norm + 1e-30)
            print(
                f"    [LGMRES-Newton {iteration:02d}] "
                f"||b - A s|| = {resid_norm:.6e} (rel {rel:.6e})"
            )
        if info != 0 and kwargs.get("verbose", False):
            print(f"  [LGMRES-Newton warning] info={info} (using best-effort solution)")

        c_new = c + self.alpha * unpack(s_c)
        gamma_k = solver._solve_oz_kspace(self._forward(solver, c_new))
        gamma_new = self._inverse(solver, gamma_k)
        return gamma_new


class CompositeStrategy(IterationStrategy):
    """
    Composite strategy: simple mixing -> DIIS -> Newton-Krylov based on error.

    Defaults to switching at simple_tol then diis_tol.
    """

    def __init__(
        self,
        simple_tol=1e-2,
        diis_tol=1e-4,
        simple_mixing=0.1,
        diis_mixing=0.1,
        depth=5,
        newton_strategy="newton-gamma",
        alpha=1.0,
        gmres_tol=1e-7,
        gmres_maxiter=20,
        gmres_restart=20,
        inner_m=30,
        outer_k=10,
        use_preconditioner=False,
    ):
        self.simple_tol = float(simple_tol)
        self.diis_tol = float(diis_tol)
        self._simple = SimpleMixing(mixing=simple_mixing)
        self._diis = DIISAcceleration(depth=depth, mixing=diis_mixing)
        newton_strategy = newton_strategy.lower()
        if newton_strategy == "newton-l":
            self._newton = NewtonLStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                inner_m=inner_m,
                outer_k=outer_k,
                use_preconditioner=use_preconditioner,
            )
        elif newton_strategy == "newton-g":
            self._newton = NewtonGStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        elif newton_strategy == "newton-gamma":
            self._newton = NewtonGammaStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        else:
            self._newton = NewtonStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        self._stage = "simple"

    def reset(self):
        self._simple.reset()
        self._diis.reset()
        self._newton.reset()
        self._stage = "simple"

    @property
    def name(self):
        return "Composite(simple->diis->newton)"

    def _maybe_switch(self, error, verbose=False):
        if error is None:
            error = float("inf")
        if self._stage == "simple" and error <= self.simple_tol:
            self._stage = "diis"
            self._diis.reset()
            if verbose:
                print(f"  [Composite] switch to DIIS (error={error:.3e})")
        if self._stage == "diis" and error <= self.diis_tol:
            self._stage = "newton-l"
            self._newton.reset()
            if verbose:
                print(f"  [Composite] switch to Newton (error={error:.3e})")

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        error = kwargs.get("error", None)
        verbose = kwargs.get("verbose", False)
        self._maybe_switch(error, verbose=verbose)
        if self._stage == "simple":
            return self._simple.update(gamma_old, gamma_trial, iteration, **kwargs)
        if self._stage == "diis":
            return self._diis.update(gamma_old, gamma_trial, iteration, **kwargs)
        return self._newton.update(gamma_old, gamma_trial, iteration, **kwargs)


class AdaptiveCompositeStrategy(IterationStrategy):
    """
    Adaptive composite strategy: simple mixing -> DIIS -> Newton based on residual trends.
    """

    def __init__(
        self,
        simple_iters_min=5,
        osc_window=10,
        stagnation_factor=0.98,
        improve_factor=1.99,
        growth_factor=1.05,
        newton_cooldown=5,
        simple_mixing=0.1,
        diis_depth=8,
        diis_mixing=0.1,
        newton_strategy="newton-l",
        alpha=1.0,
        gmres_tol=1e-6,
        gmres_maxiter=50,
        gmres_restart=None,
        inner_m=30,
        outer_k=10,
        use_preconditioner=True,
    ):
        self.simple_iters_min = int(simple_iters_min)
        self.osc_window = int(osc_window)
        self.stagnation_factor = float(stagnation_factor)
        self.improve_factor = float(improve_factor)
        self.growth_factor = float(growth_factor)
        self.newton_cooldown = int(newton_cooldown)
        self._simple = SimpleMixing(mixing=simple_mixing)
        self._diis = DIISAcceleration(depth=diis_depth, mixing=diis_mixing)
        newton_strategy = newton_strategy.lower()
        if newton_strategy == "newton-l":
            self._newton = NewtonLStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                inner_m=inner_m,
                outer_k=outer_k,
                use_preconditioner=use_preconditioner,
            )
        elif newton_strategy == "newton-g":
            self._newton = NewtonGStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        elif newton_strategy == "newton-gamma":
            self._newton = NewtonGammaStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        else:
            self._newton = NewtonStrategy(
                alpha=alpha,
                gmres_tol=gmres_tol,
                gmres_maxiter=gmres_maxiter,
                gmres_restart=gmres_restart,
                use_preconditioner=use_preconditioner,
            )
        self._stage = "simple"
        self._residual_history = deque(maxlen=self.osc_window)
        self._iter_since_newton = 10**9
        self._diis_iters = 0

    def reset(self):
        self._simple.reset()
        self._diis.reset()
        self._newton.reset()
        self._residual_history.clear()
        self._stage = "simple"
        self._iter_since_newton = 10**9
        self._diis_iters = 0

    @property
    def name(self):
        return "AdaptiveComposite(simple→diis→newton)"

    def _safe_float(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("inf")

    def _recent_ratios(self, n=3):
        if len(self._residual_history) < n + 1:
            return []
        ratios = []
        for idx in range(-n, 0):
            prev = self._residual_history[idx - 1]
            curr = self._residual_history[idx]
            denom = prev if prev != 0 else 1e-30
            ratios.append(curr / denom)
        return ratios

    def _is_oscillating(self):
        if len(self._residual_history) < 4:
            return False
        diffs = []
        hist = list(self._residual_history)
        for idx in range(1, len(hist)):
            diffs.append(hist[idx] - hist[idx - 1])
        signs = []
        for diff in diffs:
            if diff > 0:
                signs.append(1)
            elif diff < 0:
                signs.append(-1)
            else:
                signs.append(0)
        changes = 0
        last_sign = 0
        for sign in signs:
            if sign == 0:
                continue
            if last_sign != 0 and sign != last_sign:
                changes += 1
            last_sign = sign
        return changes >= max(2, len(signs) // 2)

    def _is_stagnating(self):
        if len(self._residual_history) < 6:
            return False
        current = self._residual_history[-1]
        past = self._residual_history[-6]
        return current > self.stagnation_factor * past

    def _maybe_switch(self, error, iteration, verbose=False):
        improving = False
        ratios = self._recent_ratios()
        if ratios:
            improving = all(ratio < self.improve_factor for ratio in ratios)
        oscillating = self._is_oscillating()

        if self._stage == "simple":
            if iteration >= self.simple_iters_min and improving:
                self._stage = "diis"
                self._diis.reset()
                self._diis_iters = 0
                if verbose:
                    print(f"[AdaptiveComposite] switch to DIIS (error={error:.3e})")
        elif self._stage == "diis":
            if self._diis_iters >= 15:
                recent = list(self._residual_history)[-15:]
                if recent:
                    target = 1e-4
                    band_min = 0.2 * target
                    band_max = 5.0 * target
                    in_band = min(recent) >= band_min and max(recent) <= band_max
                    if oscillating and in_band:
                        self._stage = "newton"
                        self._newton.reset()
                        self._iter_since_newton = 0
                        if verbose:
                            print(
                                "[AdaptiveComposite] switch to NEWTON "
                                "(oscillating near 1e-4)"
                            )
        else:
            if len(self._residual_history) >= 2:
                prev_error = self._residual_history[-2]
                if (
                    prev_error > 0
                    and error <= 0.1 * prev_error
                    and self._iter_since_newton >= self.newton_cooldown
                ):
                    self._stage = "diis"
                    self._diis.reset()
                    if verbose:
                        print("[AdaptiveComposite] return to DIIS (stabilized)")

    def update(self, gamma_old, gamma_trial, iteration, **kwargs):
        verbose = kwargs.get("verbose", False)
        error = kwargs.get("error", float("inf"))
        error_value = self._safe_float(error)
        self._residual_history.append(error_value)
        self._maybe_switch(error_value, iteration, verbose=verbose)
        self._iter_since_newton += 1
        if self._stage == "simple":
            return self._simple.update(gamma_old, gamma_trial, iteration, **kwargs)
        if self._stage == "diis":
            self._diis_iters += 1
            return self._diis.update(gamma_old, gamma_trial, iteration, **kwargs)
        return self._newton.update(gamma_old, gamma_trial, iteration, **kwargs)


# Factory function
def create_strategy(strategy_type, **kwargs):
    """
    Factory function to create iteration strategies.
    
    Parameters
    ----------
    strategy_type : str
        Type: 'simple', 'anderson', 'diis', 'adaptive', 'ng'
    **kwargs : dict
        Strategy-specific parameters
    
    Returns
    -------
    strategy : IterationStrategy
        Strategy object
    """
    strategies = {
        'simple': SimpleMixing,
        'anderson': AndersonAcceleration,
        'diis': DIISAcceleration,
        'adaptive': AdaptiveMixing,
        'ng': NgAcceleration,
        'newton': NewtonStrategy,
        'newton-g': NewtonGStrategy,
        'newton-gamma': NewtonGammaStrategy,
        'newton-l': NewtonLStrategy,
        'composite': CompositeStrategy,
        'adaptive-composite': AdaptiveCompositeStrategy,
    }
    
    strategy_type = strategy_type.lower()
    if strategy_type not in strategies:
        raise ValueError(f"Unknown strategy '{strategy_type}'. "
                        f"Available: {list(strategies.keys())}")
    
    return strategies[strategy_type](**kwargs)
