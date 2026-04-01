"""Default configuration for layered Lebedev cavity MOZ solver.

This module provides hardcoded default configurations for common systems.
Modify these directly or create new configuration functions for different systems.
"""

import numpy as np
from .config import (
    MOZConfig,
    MoleculeConfig,
    GridConfig,
    RotationalSamplingConfig,
    SolverConfig,
    ThermodynamicConfig,
    OutputConfig,
    PotentialConfig,
)


def create_ar_ar_lebedev() -> MOZConfig:
    """
    Create default layered-cavity configuration for Ar-Ar system (argon in argon solvent).
    
    Returns
    -------
    MOZConfig
        Configuration object for Ar-Ar system at T=100K
    """
    # Grid settings
    radial_end = 50.0
    radial_points = 1000
    start_point = 0.0  # Start from origin
    
    return MOZConfig(
        molecules=MoleculeConfig(
            mol1_file="data/ar.xyz",  # solute
            mol2_file="data/ar.xyz",  # solvent
        ),
        grid=GridConfig(
            grid_type="layered_cavity",
            lebedev_order=131,
            layer_radii=np.linspace(start_point, radial_end, radial_points).tolist(),
        ),
        rotation=RotationalSamplingConfig(
            enabled=True,
            orientation_mode="euler",  # "euler" (angles) or "quaternion" (SO(3) rotors)
            sampling_mode="deterministic",  # Used when orientation_mode="quaternion"
            n_theta=2,
            n_phi=1,
            n_gamma=1,
            n_orient=None,  # Used only for quaternion sampling (defaults to n_theta*n_phi*n_gamma)
        ),
        potential=PotentialConfig(
            method="tblite_GFN2",
            interaction_type="quantum",
            clip_min=-0.5,
            clip_max=0.5,
            cache_enabled=True,
            cache_dir="output",
        ),
        solver=SolverConfig(
            closure="HNC",
            angular_backend="samples",
            strategy="diis",
            mixing=0.1,
            depth=10,
            bootstrap_mixing=0.01,
            max_iter=200,
            tolerance=5e-7,
            print_every=1,
        ),
        thermo=ThermodynamicConfig(
            temperature=100,  # K
            density=0.00263,  # bohr^-3
        ),
        output=OutputConfig(
            output_dir="output",
            read_potential=True,
            save_potential=True,
            save_solution=True,
            save_plots=True,
            use_initial_guess=False,
            save_state_every=0,
        ),
    )


def create_water_water_config() -> MOZConfig:
    """
    Create configuration for water-water system.
    
    Returns
    -------
    MOZConfig
        Configuration object for water-water system at T=298K
    """
    radial_end = 40.0
    radial_points = 2000
    
    return MOZConfig(
        molecules=MoleculeConfig(
            mol1_file="data/water.xyz",
            mol2_file="data/water.xyz",
        ),
        grid=GridConfig(
            grid_type="layered_cavity",
            lebedev_order=131,
            layer_radii=np.linspace(0.0, radial_end, radial_points).tolist(),
        ),
        rotation=RotationalSamplingConfig(
            enabled=True,
            orientation_mode="euler",  # "euler" (angles) or "quaternion" (SO(3) rotors)
            sampling_mode="deterministic",  # Used when orientation_mode="quaternion"
            n_theta=6,
            n_phi=12,
            n_gamma=1,
            n_orient=None,  # Used only for quaternion sampling (defaults to n_theta*n_phi*n_gamma)
        ),
        potential=PotentialConfig(
            method="tblite_GFN2",
            interaction_type="quantum",
            clip_min=-0.05,
            clip_max=0.05,
            cache_enabled=True,
            cache_dir="output",
        ),
        solver=SolverConfig(
            closure="HNC",
            angular_backend="samples",
            strategy="anderson",
            mixing=0.05,
            depth=10,
            max_iter=5000,
            tolerance=1e-8,
            print_every=10,
        ),
        thermo=ThermodynamicConfig(
            temperature=298.15,
            density=0.00334,  # ~1 g/cm³ for water
        ),
        output=OutputConfig(
            output_dir="output",
            read_potential=True,
            save_potential=True,
            save_solution=True,
            save_plots=True,
            use_initial_guess=True,
            save_state_every=0,
        ),
    )
