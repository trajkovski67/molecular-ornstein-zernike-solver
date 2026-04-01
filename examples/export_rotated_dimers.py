"""Export rotated solute-solvent dimers from a single grid point.

This script loads solute/solvent XYZ files, builds a spatial grid using the
existing MOZ configuration helpers, samples SO(3) orientations with quaternions,
and writes a multi-frame XYZ for visualization (e.g., with ase gui).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from moz.config import (
    GridConfig,
    MoleculeConfig,
    MOZConfig,
    OutputConfig,
    PotentialConfig,
    RotationalSamplingConfig,
    SolverConfig,
    ThermodynamicConfig,
)
from moz.grid import SO3Grid, setup_grid
from moz.io import ANGSTROM_TO_BOHR, read_xyz

BOHR_TO_ANGSTROM = 1.0 / ANGSTROM_TO_BOHR


def _center_to_com(coords: np.ndarray) -> np.ndarray:
    return coords - np.mean(coords, axis=0)


def _write_xyz_frames(
    path: Path,
    symbols: List[str],
    frames: List[np.ndarray],
    comment_prefix: str = "dimer",
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx, coords_bohr in enumerate(frames):
            coords_ang = coords_bohr * BOHR_TO_ANGSTROM
            handle.write(f"{len(symbols)}\n")
            handle.write(f"{comment_prefix} frame={idx}\n")
            for sym, (x, y, z) in zip(symbols, coords_ang, strict=True):
                handle.write(f"{sym:2s} {x: .8f} {y: .8f} {z: .8f}\n")


def _parse_layer_radii(text: str) -> List[float]:
    return [float(val) for val in text.split(",") if val.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solute", required=True, help="Solute XYZ file")
    parser.add_argument("--solvent", required=True, help="Solvent XYZ file")
    parser.add_argument(
        "--grid-type",
        default="cartesian",
        choices=["cartesian", "fft_cartesian", "layered_cavity", "qc_grid"],
        help="Grid type to match MOZ workflow",
    )
    parser.add_argument("--r-max", type=float, default=45.0, help="Grid half-width in bohr")
    parser.add_argument("--n-points", type=int, default=128, help="Grid points per dimension")
    parser.add_argument("--lebedev-order", type=int, default=77, help="Lebedev order")
    parser.add_argument(
        "--layer-radii",
        type=_parse_layer_radii,
        default=None,
        help="Comma-separated radii for layered cavities (bohr)",
    )
    parser.add_argument("--qc-n-radial", type=int, default=2000, help="qc-grid radial nodes")
    parser.add_argument("--qc-lebedev-degree", type=int, default=77, help="qc-grid Lebedev degree")
    parser.add_argument("--qc-r-min", type=float, default=0.0, help="qc-grid minimum radius (bohr)")
    parser.add_argument("--qc-rtransform-m", type=float, default=0.1, help="qc-grid Handy-Mod m")
    parser.add_argument("--grid-index", type=int, required=True, help="Index into grid coords")
    parser.add_argument("--n-orient", type=int, required=True, help="Number of orientations")
    parser.add_argument(
        "--output",
        default="rotated_dimers.xyz",
        help="Output XYZ file (multi-frame)",
    )
    args = parser.parse_args()

    solute_sym, solute_coords = read_xyz(args.solute)
    solvent_sym, solvent_coords = read_xyz(args.solvent)

    solute_coords = _center_to_com(solute_coords)
    solvent_coords = _center_to_com(solvent_coords)

    grid_config = GridConfig(
        grid_type=args.grid_type,
        r_max=args.r_max,
        n_points=args.n_points,
        lebedev_order=args.lebedev_order,
        layer_radii=tuple(args.layer_radii) if args.layer_radii is not None else GridConfig.layer_radii,
        qc_n_radial=args.qc_n_radial,
        qc_lebedev_degree=args.qc_lebedev_degree,
        qc_r_min=args.qc_r_min,
        qc_rtransform_m=args.qc_rtransform_m,
    )

    config = MOZConfig(
        molecules=MoleculeConfig(mol1_file=args.solute, mol2_file=args.solvent),
        grid=grid_config,
        rotation=RotationalSamplingConfig(
            enabled=True,
            orientation_mode="quaternion",
            n_orient=args.n_orient,
        ),
        potential=PotentialConfig(cache_enabled=False),
        solver=SolverConfig(),
        thermo=ThermodynamicConfig(),
        output=OutputConfig(read_potential=False, save_potential=False),
    )

    centers = solute_coords
    grid = setup_grid(config, centers, verbose=False)
    coords = np.asarray(grid["coords"], dtype=float)

    if args.grid_index < 0 or args.grid_index >= coords.shape[0]:
        raise ValueError(f"grid_index out of range (0..{coords.shape[0]-1})")

    r_vec = coords[args.grid_index]
    so3_grid = SO3Grid(args.n_orient)
    rot_mats = so3_grid.rotation_matrices()

    frames = []
    symbols = solute_sym + solvent_sym
    for rot_mat in rot_mats:
        placed = solvent_coords @ rot_mat.T + r_vec
        frames.append(np.vstack([solute_coords, placed]))

    _write_xyz_frames(Path(args.output), symbols, frames, comment_prefix="rotated_dimer")


if __name__ == "__main__":
    main()
