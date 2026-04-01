"""
Configuration classes for MOZ Solver

This module provides dataclass-based configuration management for all aspects
of the molecular Ornstein-Zernike solver, including molecular systems, grids,
potentials, and solver parameters.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Literal
import numpy as np

# Grid helpers are imported here so that layered cavity construction utilities
# are available to configuration-driven entry points such as ``main_lebedev``.
from moz.grid import build_iswig_layers, compute_dV_cutcone, make_qc_becke_grid


@dataclass
class MoleculeConfig:
    """Configuration for molecular system."""
    mol1_file: str  # Path to first molecule XYZ file
    mol2_file: str  # Path to second molecule XYZ file
    mol1_name: Optional[str] = None  # Optional descriptive name for mol1
    mol2_name: Optional[str] = None  # Optional descriptive name for mol2
    
    def __post_init__(self):
        """Auto-generate names from filenames if not provided."""
        if self.mol1_name is None:
            self.mol1_name = self.mol1_file.split('/')[-1].replace('.xyz', '')
        if self.mol2_name is None:
            self.mol2_name = self.mol2_file.split('/')[-1].replace('.xyz', '')


@dataclass
class GridConfig:
    """Configuration for spatial grid."""
    grid_type: Literal["cartesian", "fft_cartesian", "layered_cavity", "qc_grid"] = "cartesian"
    r_max: float = 45.0  # Maximum radius in bohr (box size = 2*r_max)
    n_points: int = 200  # Number of grid points per dimension (total = n_points^3)
    lebedev_order: int = 77  # Angular order for layered cavities
    layer_radii: Tuple[float, ...] = (1.2, 1.4, 1.7, 2.2, 100.0)
    qc_n_radial: int = 2000  # Number of MidPoint radial nodes for qc-grid
    qc_lebedev_degree: int = 77  # Lebedev angular degree
    qc_r_min: float = 0.0  # Minimum radius for Handy-Mod transform (bohr)
    qc_rtransform_m: float = 0.1  # Handy-Mod transform parameter
    
    @property
    def description(self) -> str:
        """Human-readable grid description."""
        if self.grid_type == "layered_cavity":
            return f"{self.grid_type}_{self.lebedev_order}leb_{len(self.layer_radii)}layers"
        if self.grid_type == "qc_grid":
            return (
                f"qc_grid_{self.qc_lebedev_degree}leb_"
                f"{self.qc_n_radial}r_{self.r_max}bohr"
            )
        return f"{self.grid_type}_{self.r_max}bohr_{self.n_points}pts"


@dataclass
class RotationalSamplingConfig:
    """Configuration for orientational sampling."""
    enabled: bool = True  # False for atoms/spherical systems, True for molecules
    orientation_mode: Literal["euler", "quaternion"] = "euler"  # Sampling switch
    sampling_mode: Literal["deterministic", "haar"] = "deterministic"  # SO(3) quaternion sampling rule
    n_theta: int = 8  # Number of polar angle samples (0 to π)
    n_phi: int = 8    # Number of azimuthal angle samples (0 to 2π)
    n_gamma: int = 1  # Number of third Euler angle samples (for full SO(3))
    n_orient: Optional[int] = None  # Total orientations for quaternion sampling

    def __post_init__(self):
        """Validate rotational sampling options."""
        if self.sampling_mode not in {"deterministic", "haar"}:
            raise ValueError(
                "rotation.sampling_mode must be 'deterministic' or 'haar', "
                f"got '{self.sampling_mode}'"
            )
    
    @property
    def n_orientations(self) -> int:
        """Total number of orientations sampled."""
        if not self.enabled:
            return 1
        if self.orientation_mode == "quaternion" and self.n_orient is not None:
            return self.n_orient
        return self.n_theta * self.n_phi * self.n_gamma
    
    @property
    def description(self) -> str:
        """Human-readable sampling description."""
        if not self.enabled:
            return "no_rotation"
        return f"{self.n_orientations}orient_{self.orientation_mode}"


@dataclass
class PotentialConfig:
    """Configuration for interaction potential calculation."""
    method: str = "tblite_GFN2"  # Method: 'tblite_GFN2', 'tblite_GFN1', 'force_field', 'LJ', etc.
    interaction_type: str = "quantum"  # 'quantum', 'classical', 'analytical'
    clip_min: Optional[float] = None  # Minimum potential value (Hartree)
    clip_max: Optional[float] = None  # Maximum potential value (Hartree)
    cache_enabled: bool = True  # Enable caching of computed potentials
    cache_dir: str = "output"  # Directory for cached potentials
    n_workers: Optional[int] = None  # Number of parallel workers (None = auto)
    
    @property
    def has_clipping(self) -> bool:
        """Check if potential clipping is enabled."""
        return self.clip_min is not None or self.clip_max is not None


@dataclass
class SolverConfig:
    """Configuration for MOZ solver."""
    # Solver mode selection.
    solver_mode: Literal["fixed-point"] = "fixed-point"
    closure: Literal["HNC", "PY", "MSA", "KH", "RY", "MS", "KHANPOUR", "ERY", "HMSA", "SMSA", "VM", "BB", "CJ", "CG", "DH", "LEE", "MVERLET", "VERLET", "MHNC", "BPGG"] = "HNC"  # Closure relation
    closure_name: Literal["HNC", "PY", "MSA", "KH"] = "HNC"  # Wigner backend closure name
    angular_backend: Literal["samples", "wigner"] = "samples"  # Angular backend for rotational solves
    # Fixed-point strategy settings (used only when solver_mode == "fixed-point").
    strategy: Literal["simple", "ng", "anderson", "newton", "newton-l", "composite"] = "ng"  # Mixing strategy
    mixing: float = 0.05  # Simple mixing parameter (0 < mixing <= 1)
    mixing_method: Literal["picard", "anderson"] = "picard"  # Wigner backend mixing method
    m_hist: int = 5  # Anderson history length (Wigner backend)
    ridge: float = 1e-12  # Anderson ridge regularization (Wigner backend)
    depth: int = 5  # Anderson/Ng acceleration depth
    bootstrap_mixing: float = 0.3  # Initial mixing for first iterations
    gmres_alpha: float = 1.0  # GMRES/Newton correction damping
    gmres_tol: float = 1e-7  # GMRES tolerance
    gmres_maxiter: int = 20  # GMRES iterations
    gmres_restart: Optional[int] = 20  # GMRES restart (None uses scipy default)
    use_preconditioner: bool = False  # Apply k-space diagonal preconditioner in GMRES
    lgmres_inner_m: int = 30  # LGMRES inner iterations
    lgmres_outer_k: int = 10  # LGMRES outer iterations
    composite_simple_tol: float = 1e-2  # Composite switch: simple->DIIS
    composite_diis_tol: float = 1e-4  # Composite switch: DIIS->Newton
    composite_simple_mixing: float = 0.05  # Composite mixing for simple stage
    composite_diis_mixing: float = 0.1  # Composite mixing for DIIS stage
    composite_newton_strategy: Literal["newton", "newton-l"] = "newton"  # Composite final stage
    # Fixed-point convergence settings.
    max_iter: int = 10000  # Maximum number of iterations
    tolerance: float = 1e-12  # Convergence tolerance for residual norm
    print_every: int = 1  # Print progress every N iterations
    py_compressibility: bool = False  # Use PY compressibility-route free energy
    
    def validate(self):
        """Validate solver parameters."""
        if self.strategy in {"newton", "newton-l", "composite"}:
            # First implementation: HNC only (matches the paper formulation used here)
            if self.closure.upper() != "HNC":
                raise ValueError("newton/newton-l/composite solver currently supports closure='HNC' only")
            if self.gmres_alpha <= 0:
                raise ValueError("gmres_alpha must be > 0")
            if self.gmres_tol <= 0:
                raise ValueError("gmres_tol must be > 0")
            if self.gmres_maxiter < 1:
                raise ValueError("gmres_maxiter must be >= 1")

        if not 0 < self.mixing <= 1:
            raise ValueError(f"mixing must be in (0, 1], got {self.mixing}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if not 0 < self.bootstrap_mixing <= 1:
            raise ValueError(f"bootstrap_mixing must be in (0, 1], got {self.bootstrap_mixing}")
        if self.tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")
        if self.mixing_method not in {"picard", "anderson"}:
            raise ValueError("mixing_method must be 'picard' or 'anderson'")
        if self.m_hist < 1:
            raise ValueError(f"m_hist must be >= 1, got {self.m_hist}")
        if self.ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {self.ridge}")
        if self.angular_backend not in {"samples", "wigner"}:
            raise ValueError(f"angular_backend must be 'samples' or 'wigner', got {self.angular_backend}")


@dataclass
class ThermodynamicConfig:
    """Configuration for thermodynamic conditions."""
    temperature: float = 298.15  # Temperature in Kelvin
    density: float = 0.001  # Number density in atoms/bohr^3
    
    @property
    def beta(self) -> float:
        """Inverse temperature β = 1/(k_B*T) in Hartree^-1."""
        k_B_EH_PER_K = 3.166811563e-6  # Boltzmann constant in Hartree/Kelvin
        return 1.0 / (k_B_EH_PER_K * self.temperature)


@dataclass
class OutputConfig:
    """Configuration for output files."""
    output_dir: str = "output"
    read_potential: bool = True  # Try to load cached potential if available
    save_potential: bool = True
    save_solution: bool = True
    save_plots: bool = False
    plot_format: str = "png"  # 'png', 'pdf', 'svg'
    use_initial_guess: bool = True  # Try to load previous solution as initial guess
    save_state_every: int = 0  # Save solver state every N iterations (0 = disabled)
    keyboard_listener: bool = False  # Keyboard listener disabled by default


@dataclass
class MOZConfig:
    """
    Complete configuration for MOZ solver workflow.
    
    This is the main configuration class that bundles all settings together.
    
    Example usage:
        config = MOZConfig(
            molecules=MoleculeConfig("data/water.xyz", "data/water.xyz"),
            grid=GridConfig(r_max=45.0, n_points=200),
            rotation=RotationalSamplingConfig(enabled=True, n_theta=8, n_phi=8),
            potential=PotentialConfig(method="tblite_GFN2"),
            solver=SolverConfig(mixing=0.1, tolerance=1e-12),
            thermo=ThermodynamicConfig(temperature=298.15, density=0.001)
        )
    """
    molecules: MoleculeConfig
    grid: GridConfig = field(default_factory=GridConfig)
    rotation: RotationalSamplingConfig = field(default_factory=RotationalSamplingConfig)
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    thermo: ThermodynamicConfig = field(default_factory=ThermodynamicConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        self.solver.validate()
    
    @property
    def system_name(self) -> str:
        """Generate system identifier for filenames."""
        return f"{self.molecules.mol1_name}_{self.molecules.mol2_name}"
    
    def summary(self) -> str:
        """Generate human-readable configuration summary."""
        grid_lines = [
            "GRID:",
            f"  Type: {self.grid.grid_type}",
        ]

        if self.grid.grid_type in {"cartesian", "fft_cartesian"}:
            grid_lines.extend(
                [
                    f"  Box size: ±{self.grid.r_max} bohr",
                    f"  Points per dimension: {self.grid.n_points}",
                    f"  Total grid points: {self.grid.n_points**3:,}",
                ]
            )
        elif self.grid.grid_type == "layered_cavity":
            grid_lines.extend(
                [
                    f"  Lebedev order: {self.grid.lebedev_order}",
                    # f"  Layers: {self.grid.layer_radii}",
                    f"  Total layer count: {len(self.grid.layer_radii)}",
                ]
            )
        elif self.grid.grid_type == "qc_grid":
            grid_lines.extend(
                [
                    f"  Radial nodes: {self.grid.qc_n_radial}",
                    f"  Radial cutoff: {self.grid.r_max} bohr",
                    f"  Radial min: {self.grid.qc_r_min} bohr",
                    f"  Handy-Mod m: {self.grid.qc_rtransform_m}",
                    f"  Lebedev degree: {self.grid.qc_lebedev_degree}",
                ]
            )

        lines = [
            "="*100,
            "MOZ SOLVER CONFIGURATION",
            "="*100,
            "",
            "SYSTEM:",
            f"  Molecule 1: {self.molecules.mol1_name} ({self.molecules.mol1_file})",
            f"  Molecule 2: {self.molecules.mol2_name} ({self.molecules.mol2_file})",
            "",
            *grid_lines,
            "",
            "ORIENTATIONAL SAMPLING:",
            f"  Enabled: {self.rotation.enabled}",
            f"  Mode: {self.rotation.orientation_mode}",
            f"  SO(3) sampling mode: {self.rotation.sampling_mode}",
            f"  Theta samples: {self.rotation.n_theta}",
            f"  Phi samples: {self.rotation.n_phi}",
            f"  Gamma samples: {self.rotation.n_gamma}",
            f"  Total orientations: {self.rotation.n_orientations}",
            "",
            "POTENTIAL:",
            f"  Method: {self.potential.method}",
            f"  Type: {self.potential.interaction_type}",
            f"  Clipping: {f'[{self.potential.clip_min}, {self.potential.clip_max}]' if self.potential.has_clipping else 'None'}",
            f"  Caching: {'Enabled' if self.potential.cache_enabled else 'Disabled'}",
            "",
            "THERMODYNAMICS:",
            f"  Temperature: {self.thermo.temperature} K",
            f"  Density: {self.thermo.density} atoms/bohr**3",
            f"  Beta (1/kT): {self.thermo.beta:.2f} Hartree**-1",
            "",
            "SOLVER:",
            f"  Closure: {self.solver.closure}",
            f"  Strategy: {self.solver.strategy}",
            f"  Mixing: {self.solver.mixing}",
            f"  Depth: {self.solver.depth}",
            f"  Bootstrap mixing: {self.solver.bootstrap_mixing}",
            f"  Max iterations: {self.solver.max_iter}",
            f"  Tolerance: {self.solver.tolerance:.2e}",
            "",
            "OUTPUT:",
            f"  Directory: {self.output.output_dir}",
            f"  Read potential cache: {self.output.read_potential}",
            f"  Save potential: {self.output.save_potential}",
            f"  Save solution: {self.output.save_solution}",
            f"  Use initial guess: {self.output.use_initial_guess}",
            f"  Save state every: {self.output.save_state_every} iterations" if self.output.save_state_every > 0 else "  Save state: Disabled",
            "="*100,
        ]
        return "\n".join(lines)


# ==============================================================================
# HELPER FUNCTIONS FOR CONFIGURATION-BASED SETUP
# ==============================================================================

def create_grid_from_config(config: MOZConfig):
    """
    Create spatial grid from configuration.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    
    Returns
    -------
    dict
        Dictionary describing the constructed grid. Cartesian grids include
        ``x``, ``y``, ``z``, ``dx``, ``dV``, ``r_grid``, and flattened ``coords``.
        Layered cavities require molecular centers and are constructed via
        :func:`create_layered_grid_from_config`.
    """
    from moz.grid import (
        make_cartesian_grid,
        make_fft_cartesian_grid,
        build_iswig_layers,
        compute_dV_cutcone,
    )

    if config.grid.grid_type in {"cartesian", "fft_cartesian"}:
        if config.grid.grid_type == "cartesian":
            x, y, z, dx, dV = make_cartesian_grid(config.grid.r_max, config.grid.n_points)
        else:
            x, y, z, dx, dV = make_fft_cartesian_grid(config.grid.r_max, config.grid.n_points)

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        r_grid = np.stack((X, Y, Z), axis=-1)

        return {
            "grid_type": config.grid.grid_type,
            "x": x,
            "y": y,
            "z": z,
            "dx": dx,
            "dV": dV,
            "r_grid": r_grid,
            "coords": r_grid.reshape(-1, 3),
        }

    if config.grid.grid_type == "layered_cavity":
        raise ValueError(
            "Layered cavity grids require nuclear centers; call create_layered_grid_from_config "
            "with centers provided."
        )

    if config.grid.grid_type == "qc_grid":
        raise ValueError(
            "qc_grid grids require nuclear centers and atomic numbers; call "
            "create_qc_grid_from_config with centers and numbers provided."
        )

    raise ValueError(f"Unsupported grid type: {config.grid.grid_type}")


def create_layered_grid_from_config(config: MOZConfig, centers: np.ndarray):
    """Create non-uniform layered cavity grid from configuration and centers."""
    if config.grid.grid_type != "layered_cavity":
        raise ValueError("layered_cavity grid_type required for layered grid creation")

    radii = np.asarray(config.grid.layer_radii, dtype=float)
    layers_xyz, layers_area, numbering_list = build_iswig_layers(centers, radii, config.grid.lebedev_order)
    dV = compute_dV_cutcone(layers_xyz, layers_area, radii)
    coords = np.vstack(layers_xyz)
    layers_numbering = np.concatenate(numbering_list)

    return {
        "grid_type": config.grid.grid_type,
        "coords": coords,
        "dV": dV,
        "x": None,
        "y": None,
        "z": None,
        "dx": None,
        "r_grid": None,
        "radii": radii,
        "lebedev_order": config.grid.lebedev_order,
        "layers_xyz": layers_xyz,
        "layers_area": layers_area,
        "layers_numbering": layers_numbering,
    }


def create_qc_grid_from_config(
    config: MOZConfig, centers: np.ndarray, atomic_numbers: np.ndarray
) -> dict:
    """Create a qc-grid Becke–Lebedev molecular grid from configuration."""

    if config.grid.grid_type != "qc_grid":
        raise ValueError("qc_grid grid_type required for qc-grid construction")

    molgrid = make_qc_becke_grid(
        centers=centers,
        atomic_numbers=atomic_numbers,
        r_max=config.grid.r_max,
        n_radial=config.grid.qc_n_radial,
        lebedev_degree=config.grid.qc_lebedev_degree,
        r_min=config.grid.qc_r_min,
        rtransform_m=config.grid.qc_rtransform_m,
    )

    return {
        "grid_type": config.grid.grid_type,
        "coords": np.asarray(molgrid.points, dtype=float),
        "dV": np.asarray(molgrid.weights, dtype=float),
        "x": None,
        "y": None,
        "z": None,
        "dx": None,
        "r_grid": None,
        "r_max": config.grid.r_max,
        "n_radial": config.grid.qc_n_radial,
        "lebedev_degree": config.grid.qc_lebedev_degree,
        "r_min": config.grid.qc_r_min,
        "rtransform_m": config.grid.qc_rtransform_m,
    }


def create_euler_angles_from_config(config: MOZConfig):
    """
    Create Euler angle array from configuration.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    
    Returns
    -------
    ndarray
        Euler angles array with shape (n_orientations, 3)
        Each row is [theta, phi, gamma] in radians
    """
    if not config.rotation.enabled:
        # Single identity orientation for spherically symmetric systems
        return np.array([[0.0, 0.0, 0.0]])
    if config.rotation.orientation_mode != "euler":
        raise ValueError(
            "Euler angle sampling requested but orientation_mode is "
            f"'{config.rotation.orientation_mode}'"
        )
    
    # Generate Euler angles (ZYZ convention)
    theta = np.linspace(0, np.pi, config.rotation.n_theta)
    phi = np.linspace(0, 2*np.pi, config.rotation.n_phi)
    
    if config.rotation.n_gamma > 1:
        gamma = np.linspace(0, 2*np.pi, config.rotation.n_gamma)
        euler_angles = np.array([[t, p, g] 
                                for t in theta 
                                for p in phi 
                                for g in gamma])
    else:
        # Gamma = 0 (sufficient for many cases)
        euler_angles = np.array([[t, p, 0.0] 
                                for t in theta 
                                for p in phi])
    
    return euler_angles


def load_molecules_from_config(config: MOZConfig):
    """
    Load molecular structures from configuration.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    
    Returns
    -------
    tuple
        (u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers) where:
        - u_sym, v_sym: element symbols
        - u_coords, v_coords: coordinates in Bohr
        - u_numbers, v_numbers: atomic numbers
    """
    from moz.io import read_xyz, atom_number_from_symbol
    
    # Load molecule 1 (solute)
    u_sym, u_coords = read_xyz(config.molecules.mol1_file)
    u_numbers = np.array([atom_number_from_symbol(sym) for sym in u_sym])
    
    # Load molecule 2 (solvent)
    v_sym, v_coords = read_xyz(config.molecules.mol2_file)
    v_numbers = np.array([atom_number_from_symbol(sym) for sym in v_sym])
    
    return u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers


# ==============================================================================
# LEGACY COMPATIBILITY
# ==============================================================================

# Legacy compatibility class (for old code that uses the original Config)
@dataclass
class Config:
    """Legacy configuration class (deprecated - use MOZConfig instead)."""
    temperature: float
    density: float
    beta: float
    l_max: int
    r_grid: object
    omega_grid: object
    mixing_params: dict
