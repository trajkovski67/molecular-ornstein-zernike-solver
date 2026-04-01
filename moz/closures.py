"""
Closure Relations for Integral Equations

Provides different closure approximations for the Ornstein-Zernike equation.
Each closure defines the relationship between c(r), h(r), and u(r),
including Rogers-Young (RY) and Ballone-Pastore-Galli-Gazzillo (BPGG) closures.

References:
    - Hansen & McDonald, "Theory of Simple Liquids" (2013)
    - Rossky et al., Mol. Phys. 50, 1263 (1983)
"""

import numpy as np
from abc import ABC, abstractmethod

try:
    import cupy as cp
    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False
    cp = None

try:
    import numexpr as ne
except ImportError:
    ne = None

class ClosureRelation(ABC):
    """
    Abstract base class for closure relations.
    
    A closure relation defines how to compute c(r) from gamma(r) = h(r) - c(r)
    given the potential u(r) and temperature beta = 1/(kB*T).
    """
    
    def __init__(self, neg_beta_u, exp_cap=30.0):
        """
        Parameters
        ----------
        neg_beta_u : ndarray or cupy.ndarray
            Precomputed -beta*u(r) array
        exp_cap : float
            Maximum exponential argument for numerical stability
        """
        self.neg_beta_u = neg_beta_u
        self.exp_cap = exp_cap
        self.use_gpu = HAVE_CUPY and isinstance(neg_beta_u, cp.ndarray)
    
    @abstractmethod
    def apply(self, gamma):
        """
        Apply closure relation to compute c(r) from gamma(r).
        
        Parameters
        ----------
        gamma : ndarray or cupy.ndarray
            Indirect correlation function gamma(r) = h(r) - c(r)
        
        Returns
        -------
        c : ndarray or cupy.ndarray
            Direct correlation function c(r)
        """
        pass
    
    @property
    @abstractmethod
    def name(self):
        """Return human-readable name of closure."""
        pass


class HNCClosure(ClosureRelation):
    """
    Hypernetted-Chain (HNC) closure.
    
    Most accurate for systems with strong electrostatic interactions.
    
    Relation: c(r) = exp(-beta*u(r) + gamma(r)) - 1 - gamma(r)
    
    References:
        - Barker & Henderson, Rev. Mod. Phys. 48, 587 (1976)
    """
    
    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        
        # Compute exponent with overflow protection
        exponent = self.neg_beta_u + gamma
        exponent = xp.clip(exponent, -self.exp_cap, self.exp_cap)
        
        # HNC: c = exp(-beta*u + gamma) - 1 - gamma
        c = xp.exp(exponent) - 1.0 - gamma
        
        return c
    
    @property
    def name(self):
        return "HNC"


class PYClosure(ClosureRelation):
    """
    Percus-Yevick (PY) closure.
    
    Good for hard-sphere-like systems, faster convergence than HNC.
    
    Relation: c(r) = [exp(-beta*u(r)) - 1] * [1 + gamma(r)]
    
    References:
        - Percus & Yevick, Phys. Rev. 110, 1 (1958)
    """
    
    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        
        # Compute exp(-beta*u) with overflow protection
        exponent = xp.clip(self.neg_beta_u, -self.exp_cap, self.exp_cap)
        
        # PY: c = [exp(-beta*u) - 1] * [1 + gamma]
        if ne is not None and xp is np:
            exp_neg_beta_u = ne.evaluate('exp(exponent)')
            c = ne.evaluate('(exp_neg_beta_u - 1.0) * (1.0 + gamma)')
        else:
            exp_neg_beta_u = xp.exp(exponent)
            c = (exp_neg_beta_u - 1.0) * (1.0 + gamma)
        
        return c
    
    @property
    def name(self):
        return "PY"


class MSAClosure(ClosureRelation):
    """
    Mean Spherical Approximation (MSA) closure.
    
    Linear closure, very fast but less accurate. Good for initial guesses.
    
    Relation: c(r) = -beta*u(r) + gamma(r)  for r > d (outside core)
              c(r) = -1 - gamma(r)          for r <= d (hard core)
    
    Note: Simplified version without explicit hard core for continuous potentials.
    
    References:
        - Waisman & Lebowitz, J. Chem. Phys. 52, 4307 (1970)
    """
    
    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        
        # MSA (simplified): c = -beta*u + gamma
        c = self.neg_beta_u + gamma
        
        return c
    
    @property
    def name(self):
        return "MSA"


class KHClosure(ClosureRelation):
    """
    Kovalenko-Hirata (KH) closure.
    
    Developed for molecular liquids, bridges HNC and PY.
    Often provides better convergence for complex systems.
    
    Relation: c(r) = exp(min(-beta*u(r) + gamma(r), 0)) - 1  if gamma < 0
              c(r) = -beta*u(r) + gamma(r)                    if gamma >= 0
    
    References:
        - Kovalenko & Hirata, J. Chem. Phys. 110, 10095 (1999)
    """
    
    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        
        # KH closure combines HNC (attractive) and linearization (repulsive)
        exponent = self.neg_beta_u + gamma
        
        # Region 1: gamma < 0 (attractive region) - use HNC-like form
        # Region 2: gamma >= 0 (repulsive region) - use linearization
        
        # For negative gamma: c = exp(min(exponent, 0)) - 1
        # For positive gamma: c = -beta*u + gamma
        
        mask_negative = gamma < 0
        
        c = xp.zeros_like(gamma)
        
        # Attractive region (HNC with cap at 0)
        exp_arg = xp.where(mask_negative, xp.minimum(exponent, 0.0), 0.0)
        c = xp.where(mask_negative, xp.exp(exp_arg) - 1.0, c)
        
        # Repulsive region (linearized)
        c = xp.where(~mask_negative, self.neg_beta_u + gamma, c)
        
        return c
    
    @property
    def name(self):
        return "KH"


class RogersYoungClosure(ClosureRelation):
    """
    Rogers-Young (RY) closure.

    Uses the Rogers-Young bridge function with a mixing parameter alpha:

        f(r) = 1 - exp(-alpha * r)
        b(r) = ln((exp(f(r) * gamma(r)) - 1) / f(r) + 1) - gamma(r)

    Closure relation:

        c(r) = exp(-beta*u(r) + gamma(r) + b(r)) - 1 - gamma(r)

    References:
        - Rogers, Forrest J., and David A. Young. "New, thermodynamically consistent,
          integral equation for simple fluids." Physical Review A 30.2 (1984): 999.
    """

    def __init__(self, neg_beta_u, r, alpha=0.05, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.alpha = alpha

        if self.use_gpu:
            xp = cp
            if isinstance(r, np.ndarray):
                r = cp.asarray(r)
        else:
            xp = np
            if HAVE_CUPY and isinstance(r, cp.ndarray):
                r = cp.asnumpy(r)

        self.f = 1.0 - xp.exp(-self.alpha * r)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np

        tiny = xp.finfo(gamma.dtype).tiny

        f_gamma = self.f * gamma
        f_gamma = xp.clip(f_gamma, -self.exp_cap, self.exp_cap)
        exp_f_gamma = xp.exp(f_gamma)

        small_f = self.f < 1e-12
        safe_f = xp.where(small_f, 1.0, self.f)
        a_regular = (exp_f_gamma - 1.0) / safe_f + 1.0
        a_regular = xp.maximum(a_regular, tiny)
        b_regular = xp.log(a_regular) - gamma

        a_small = xp.maximum(1.0 + gamma, tiny)
        b_small = xp.log(a_small) - gamma

        b = xp.where(small_f, b_small, b_regular)

        exponent = self.neg_beta_u + gamma + b
        exponent = xp.clip(exponent, -self.exp_cap, self.exp_cap)
        c = xp.exp(exponent) - 1.0 - gamma

        return c

    @property
    def name(self):
        return "RY"


class BallonePastoreGalliGazzillo(ClosureRelation):
    """Ballone-Pastore-Galli-Gazzillo (BPGG) closure.

    Uses the bridge function

        b(r) = (1 + s * gamma(r))**(1/s) - gamma(r) - 1

    with free parameter ``s`` and closure relation

        g(r) = exp(-beta*u(r)) * (1 + s * gamma(r))**(1/s)

    so that

        c(r) = g(r) - 1 - gamma(r).

    In the limit ``s -> 0``, this recovers the HNC form

        g(r) -> exp(-beta*u(r) + gamma(r)).
    """

    def __init__(self, neg_beta_u, s, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.s = float(s)

    def _closure_factor(self, gamma, xp):
        """Return ``(1 + s*gamma)**(1/s)`` with a safe ``s -> 0`` limit."""
        if abs(self.s) < 1e-8:
            gamma_capped = xp.clip(gamma, -self.exp_cap, self.exp_cap)
            return xp.exp(gamma_capped)

        base = 1.0 + self.s * gamma
        tiny = xp.finfo(gamma.dtype).tiny
        base_safe = xp.maximum(base, tiny)
        return xp.power(base_safe, 1.0 / self.s)

    def bridge_function(self, gamma):
        """Compute the BPGG bridge function ``b(r)`` from ``gamma(r)``."""
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np

        return self._closure_factor(gamma, xp) - gamma - 1.0

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np

        exponent = xp.clip(self.neg_beta_u, -self.exp_cap, self.exp_cap)
        exp_neg_beta_u = xp.exp(exponent)
        g = exp_neg_beta_u * self._closure_factor(gamma, xp)
        c = g - 1.0 - gamma
        return c

    @property
    def name(self):
        return "BPGG"


class MartynovSarkisovClosure(ClosureRelation):
    """Martynov-Sarkisov closure.

    b(r) = -sqrt(1 + 2*gamma(r)) + 1 - gamma(r)
    """

    def bridge_function(self, gamma, xp):
        tiny = xp.finfo(gamma.dtype).tiny
        return -xp.sqrt(xp.maximum(1.0 + 2.0 * gamma, tiny)) + 1.0 - gamma

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        b = self.bridge_function(gamma, xp)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "MS"


class KhanpourClosure(ClosureRelation):
    """Khanpour closure.

    b(r) = (1/alpha) * ln(1 + alpha*gamma(r)) - gamma(r)
    """

    def __init__(self, neg_beta_u, alpha=1.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.alpha = float(alpha)

    def bridge_function(self, gamma, xp):
        tiny = xp.finfo(gamma.dtype).tiny
        if abs(self.alpha) < 1e-12:
            return 0.5 * gamma * gamma
        return (1.0 / self.alpha) * xp.log(xp.maximum(1.0 + self.alpha * gamma, tiny)) - gamma

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        b = self.bridge_function(gamma, xp)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "KHANPOUR"


class ExtendedRogersYoungClosure(ClosureRelation):
    """Extended Rogers-Young closure.

    f(r)=1-exp(-alpha r), phi=(exp(f*gamma)-1)/f,
    b(r)=ln(a*phi(r)^2+phi(r)+1)-gamma(r).
    """

    def __init__(self, neg_beta_u, r, alpha=0.05, a=0.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.alpha = float(alpha)
        self.a = float(a)
        if self.use_gpu:
            xp = cp
            if isinstance(r, np.ndarray):
                r = cp.asarray(r)
        else:
            xp = np
            if HAVE_CUPY and isinstance(r, cp.ndarray):
                r = cp.asnumpy(r)
        self.f = 1.0 - xp.exp(-self.alpha * r)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        tiny = xp.finfo(gamma.dtype).tiny
        fg = xp.clip(self.f * gamma, -self.exp_cap, self.exp_cap)
        exp_fg = xp.exp(fg)
        small_f = self.f < 1e-12
        safe_f = xp.where(small_f, 1.0, self.f)
        phi_regular = (exp_fg - 1.0) / safe_f
        phi_small = gamma
        phi = xp.where(small_f, phi_small, phi_regular)
        arg = xp.maximum(self.a * phi * phi + phi + 1.0, tiny)
        b = xp.log(arg) - gamma
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "ERY"


class _LongRangeGammaClosure(ClosureRelation):
    def __init__(self, neg_beta_u, u_lr=None, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        if u_lr is None:
            u_lr = np.zeros_like(neg_beta_u)
        if self.use_gpu and isinstance(u_lr, np.ndarray):
            u_lr = cp.asarray(u_lr)
        self.u_lr = u_lr

    def _gamma_star(self, gamma):
        return gamma - self.u_lr


class ZerahHansenClosure(_LongRangeGammaClosure):
    """Zerah-Hansen (HMSA) closure."""

    def __init__(self, neg_beta_u, r, alpha=0.05, u_lr=None, exp_cap=30.0):
        super().__init__(neg_beta_u, u_lr=u_lr, exp_cap=exp_cap)
        self.alpha = float(alpha)
        if self.use_gpu:
            xp = cp
            if isinstance(r, np.ndarray):
                r = cp.asarray(r)
        else:
            xp = np
            if HAVE_CUPY and isinstance(r, cp.ndarray):
                r = cp.asnumpy(r)
        self.f = 1.0 - xp.exp(-self.alpha * r)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        tiny = xp.finfo(gamma.dtype).tiny
        fgs = xp.clip(self.f * gs, -self.exp_cap, self.exp_cap)
        exp_fgs = xp.exp(fgs)
        small_f = self.f < 1e-12
        safe_f = xp.where(small_f, 1.0, self.f)
        a_regular = (exp_fgs - 1.0) / safe_f + 1.0
        a_small = 1.0 + gs
        a = xp.where(small_f, a_small, a_regular)
        b = xp.log(xp.maximum(a, tiny)) - gs
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "HMSA"


class SMSAClosure(_LongRangeGammaClosure):
    """SMSA closure with gamma*=gamma-u_LR and b=ln(1+gamma*)-gamma*."""

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        tiny = xp.finfo(gamma.dtype).tiny
        b = xp.log(xp.maximum(1.0 + gs, tiny)) - gs
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "SMSA"


class VompeMartynovClosure(_LongRangeGammaClosure):
    """Vompe-Martynov closure with gamma*=gamma-u_LR."""

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        tiny = xp.finfo(gamma.dtype).tiny
        b = xp.sqrt(xp.maximum(1.0 + 2.0 * gs, tiny)) - gs - 1.0
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "VM"


class BomontBretonnetClosure(_LongRangeGammaClosure):
    """Bomont-Bretonnet closure with parameter f."""

    def __init__(self, neg_beta_u, f=0.0, u_lr=None, exp_cap=30.0):
        super().__init__(neg_beta_u, u_lr=u_lr, exp_cap=exp_cap)
        self.f = float(f)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        tiny = xp.finfo(gamma.dtype).tiny
        b = xp.sqrt(xp.maximum(1.0 + 2.0 * gs + self.f * gs * gs, tiny)) - gs - 1.0
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "BB"


class CharpentierJakseClosure(_LongRangeGammaClosure):
    """Charpentier-Jakse closure."""

    def __init__(self, neg_beta_u, alpha=1.0, u_lr=None, exp_cap=30.0):
        super().__init__(neg_beta_u, u_lr=u_lr, exp_cap=exp_cap)
        self.alpha = float(alpha)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        tiny = xp.finfo(gamma.dtype).tiny
        if abs(self.alpha) < 1e-12:
            b = -0.5 * gs * gs
        else:
            b = (xp.sqrt(xp.maximum(1.0 + 4.0 * self.alpha * gs, tiny)) - 2.0 * self.alpha * gs - 1.0) / (2.0 * self.alpha)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "CJ"


class ChoudhuryGhoshClosure(_LongRangeGammaClosure):
    """Choudhury-Ghosh closure."""

    def __init__(self, neg_beta_u, alpha=1.0, u_lr=None, exp_cap=30.0):
        super().__init__(neg_beta_u, u_lr=u_lr, exp_cap=exp_cap)
        self.alpha = float(alpha)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        denom = 1.0 + self.alpha * gs
        b_pos = -(gs * gs) / (2.0 * denom)
        b_neg = -0.5 * gs * gs
        b = xp.where(gs > 0, b_pos, b_neg)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "CG"


class DuhHaymetClosure(_LongRangeGammaClosure):
    """Duh-Haymet closure."""

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = self._gamma_star(gamma)
        poly = 1.0 + (5.0 * gs + (11.0 / 7.0) * gs + 9.0) * gs
        b_pos = -0.5 * gs * gs * poly
        b_neg = -0.5 * gs * gs
        b = xp.where(gs > 0, b_pos, b_neg)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "DH"


class LeeClosure(ClosureRelation):
    """Lee closure with parameters zeta, phi, alpha, rho and Mayer-f function."""

    def __init__(self, neg_beta_u, mayer_f, zeta=1.0, phi=1.0, alpha=1.0, rho=0.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.zeta = float(zeta)
        self.phi = float(phi)
        self.alpha = float(alpha)
        self.rho = float(rho)
        if self.use_gpu and isinstance(mayer_f, np.ndarray):
            mayer_f = cp.asarray(mayer_f)
        self.mayer_f = mayer_f

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        gs = gamma + 0.5 * self.rho * self.mayer_f
        frac = (self.phi * self.alpha * gs) / (1.0 + self.alpha * gs)
        b = -0.5 * self.zeta * gs * gs * (1.0 - frac)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "LEE"


class ModifiedVerletClosure(ClosureRelation):
    """Modified Verlet closure."""

    def __init__(self, neg_beta_u, alpha=1.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.alpha = float(alpha)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        b_pos = -(gamma * gamma) / (2.0 * (1.0 + self.alpha * gamma))
        b_neg = -0.5 * gamma * gamma
        b = xp.where(gamma >= 0, b_pos, b_neg)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "MVERLET"


class VerletClosure(ClosureRelation):
    """Verlet closure: b = -A*gamma^2/[2*(1+B*gamma/2)]."""

    def __init__(self, neg_beta_u, A=1.0, B=8.0 / 5.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.A = float(A)
        self.B = float(B)

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        b = -self.A * gamma * gamma / (2.0 * (1.0 + 0.5 * self.B * gamma))
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "VERLET"


class MHNCClosure(ClosureRelation):
    """Modified HNC closure using a hard-sphere bridge b_HS(r; eta, sigma)."""

    def __init__(self, neg_beta_u, eta, sigma=1.0, exp_cap=30.0):
        super().__init__(neg_beta_u, exp_cap)
        self.eta = float(eta)
        self.sigma = float(sigma)

    def bridge_function(self, gamma, xp):
        x = xp.abs(gamma / self.sigma)
        eta = self.eta
        a1 = -0.5 * eta * (1.0 + eta)
        a2 = eta * (2.0 - eta)
        a3 = -eta * eta
        a4 = eta * (1.0 + 0.5 * eta)
        a5 = -0.5 * eta * eta
        a6 = 0.125 * eta * eta
        num = a1 * x + a2 * x * x + a3 * x * x * x
        den = 1.0 + a4 * x + a5 * x * x + a6 * x * x * x
        return num / den

    def apply(self, gamma):
        if self.use_gpu:
            xp = cp
            if isinstance(gamma, np.ndarray):
                gamma = cp.asarray(gamma)
        else:
            xp = np
        b = self.bridge_function(gamma, xp)
        exponent = xp.clip(self.neg_beta_u + gamma + b, -self.exp_cap, self.exp_cap)
        return xp.exp(exponent) - 1.0 - gamma

    @property
    def name(self):
        return "MHNC"


# Factory function for easy creation
def create_closure(closure_type, neg_beta_u, exp_cap=30.0, **kwargs):
    """
    Factory function to create closure objects.
    
    Parameters
    ----------
    closure_type : str
        Type of closure: 'HNC', 'PY', 'MSA', 'KH', 'RY', 'MS', 'KHANPOUR', 'ERY', 'HMSA', 'SMSA', 'VM', 'BB', 'CJ', 'CG', 'DH', 'LEE', 'MVERLET', 'VERLET', 'MHNC', 'BPGG'
    neg_beta_u : ndarray or cupy.ndarray
        Precomputed -beta*u(r) array
    exp_cap : float
        Maximum exponential argument
    **kwargs : dict
        Additional parameters for closures that require them (e.g., RY needs r, alpha; BPGG uses s, default 1.0)
    
    Returns
    -------
    closure : ClosureRelation
        Closure relation object
    """
    closures = {
        'HNC': HNCClosure,
        'PY': PYClosure,
        'MSA': MSAClosure,
        'KH': KHClosure,
        'RY': RogersYoungClosure,
        'ROGERS-YOUNG': RogersYoungClosure,
        'MS': MartynovSarkisovClosure,
        'MARTYNOV-SARKISOV': MartynovSarkisovClosure,
        'KHANPOUR': KhanpourClosure,
        'ERY': ExtendedRogersYoungClosure,
        'EXTENDED-ROGERS-YOUNG': ExtendedRogersYoungClosure,
        'HMSA': ZerahHansenClosure,
        'ZERAH-HANSEN': ZerahHansenClosure,
        'SMSA': SMSAClosure,
        'VM': VompeMartynovClosure,
        'VOMPE-MARTYNOV': VompeMartynovClosure,
        'BB': BomontBretonnetClosure,
        'BOMONT-BRETONNET': BomontBretonnetClosure,
        'CJ': CharpentierJakseClosure,
        'CHARPENTIER-JAKSE': CharpentierJakseClosure,
        'CG': ChoudhuryGhoshClosure,
        'CHOUDHURY-GHOSH': ChoudhuryGhoshClosure,
        'DH': DuhHaymetClosure,
        'DUH-HAYMET': DuhHaymetClosure,
        'LEE': LeeClosure,
        'MVERLET': ModifiedVerletClosure,
        'MODIFIED-VERLET': ModifiedVerletClosure,
        'VERLET': VerletClosure,
        'MHNC': MHNCClosure,
        'BPGG': BallonePastoreGalliGazzillo,
        'BALLONE-PASTORE-GALLI-GAZZILLO': BallonePastoreGalliGazzillo,
    }
    
    closure_type = closure_type.upper()
    if closure_type in ('RY', 'ROGERS-YOUNG'):
        r = kwargs.get('r')
        if r is None:
            raise ValueError("RY closure requires 'r' array in kwargs.")
        alpha = kwargs.get('alpha', 0.5)
        return RogersYoungClosure(neg_beta_u, r=r, alpha=alpha, exp_cap=exp_cap)
    if closure_type in ('KHANPOUR',):
        alpha = kwargs.get('alpha', 1.0)
        return KhanpourClosure(neg_beta_u, alpha=alpha, exp_cap=exp_cap)
    if closure_type in ('ERY', 'EXTENDED-ROGERS-YOUNG'):
        r = kwargs.get('r')
        if r is None:
            raise ValueError("Extended Rogers-Young closure requires 'r' array in kwargs.")
        alpha = kwargs.get('alpha', 0.5)
        a = kwargs.get('a', 0.0)
        return ExtendedRogersYoungClosure(neg_beta_u, r=r, alpha=alpha, a=a, exp_cap=exp_cap)
    if closure_type in ('HMSA', 'ZERAH-HANSEN'):
        r = kwargs.get('r')
        if r is None:
            raise ValueError("HMSA closure requires 'r' array in kwargs.")
        alpha = kwargs.get('alpha', 0.5)
        u_lr = kwargs.get('u_lr')
        return ZerahHansenClosure(neg_beta_u, r=r, alpha=alpha, u_lr=u_lr, exp_cap=exp_cap)
    if closure_type in ('SMSA',):
        return SMSAClosure(neg_beta_u, u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('VM', 'VOMPE-MARTYNOV'):
        return VompeMartynovClosure(neg_beta_u, u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('BB', 'BOMONT-BRETONNET'):
        return BomontBretonnetClosure(neg_beta_u, f=kwargs.get('f', 0.0), u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('CJ', 'CHARPENTIER-JAKSE'):
        return CharpentierJakseClosure(neg_beta_u, alpha=kwargs.get('alpha', 1.0), u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('CG', 'CHOUDHURY-GHOSH'):
        return ChoudhuryGhoshClosure(neg_beta_u, alpha=kwargs.get('alpha', 1.0), u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('DH', 'DUH-HAYMET'):
        return DuhHaymetClosure(neg_beta_u, u_lr=kwargs.get('u_lr'), exp_cap=exp_cap)
    if closure_type in ('LEE',):
        mayer_f = kwargs.get('mayer_f')
        if mayer_f is None:
            raise ValueError("Lee closure requires 'mayer_f' array in kwargs.")
        return LeeClosure(
            neg_beta_u,
            mayer_f=mayer_f,
            zeta=kwargs.get('zeta', 1.0),
            phi=kwargs.get('phi', 1.0),
            alpha=kwargs.get('alpha', 1.0),
            rho=kwargs.get('rho', 0.0),
            exp_cap=exp_cap,
        )
    if closure_type in ('MVERLET', 'MODIFIED-VERLET'):
        return ModifiedVerletClosure(neg_beta_u, alpha=kwargs.get('alpha', 1.0), exp_cap=exp_cap)
    if closure_type in ('VERLET',):
        return VerletClosure(neg_beta_u, A=kwargs.get('A', 1.0), B=kwargs.get('B', 8.0/5.0), exp_cap=exp_cap)
    if closure_type in ('MHNC',):
        eta = kwargs.get('eta')
        if eta is None:
            raise ValueError("MHNC closure requires 'eta' in kwargs.")
        sigma = kwargs.get('sigma', 1.0)
        return MHNCClosure(neg_beta_u, eta=eta, sigma=sigma, exp_cap=exp_cap)
    if closure_type in ('BPGG', 'BALLONE-PASTORE-GALLI-GAZZILLO'):
        s = kwargs.get('s', 1.0)
        return BallonePastoreGalliGazzillo(neg_beta_u, s=s, exp_cap=exp_cap)
    if closure_type not in closures:
        raise ValueError(f"Unknown closure type '{closure_type}'. "
                        f"Available: {list(closures.keys())}")
    
    return closures[closure_type](neg_beta_u, exp_cap)
