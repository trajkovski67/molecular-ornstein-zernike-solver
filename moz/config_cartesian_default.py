"""Default configuration for Cartesian grid MOZ solver.

This module provides hardcoded default configurations for common systems.
Modify these directly or create new configuration functions for different systems.
"""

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


def create_cartesian() -> MOZConfig:
    """
    Create default Cartesian grid configuration for Ar-Ar system (argon in argon solvent).

    Returns
    -------
    MOZConfig
        Configuration object for Ar-Ar system at T=84.4K
    """
    return MOZConfig(
        molecules=MoleculeConfig(
            mol1_file="data/ar.xyz",  # solute
            mol2_file="data/ar.xyz",  # solvent
        ),
        grid=GridConfig(
            grid_type="cartesian",
            r_max=45.0,
            n_points=128,
        ),
        rotation=RotationalSamplingConfig(
            enabled=False,
            orientation_mode="quaternion",  # "euler" (angles) or "quaternion" (SO(3) rotors)
            sampling_mode="deterministic",  # "deterministic" (Halton) or "haar" (iid Haar-random)
            n_theta=3,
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
            temperature=200,  # K
            density=0.001,  # bohr^-3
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
