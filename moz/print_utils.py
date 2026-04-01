"""Printing utilities for MOZ solver diagnostics and progress reporting."""

import numpy as np
from typing import Optional


def print_section_header(title: str, width: int = 100) -> None:
    """Print a formatted section header.
    
    Parameters
    ----------
    title : str
        Section title
    width : int
        Width of the header line
    """
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def print_molecule_info(config, u_sym, u_coords, v_sym, v_coords) -> None:
    """Print information about loaded molecules.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    u_sym : list
        Solute atomic symbols
    u_coords : ndarray
        Solute coordinates
    v_sym : list
        Solvent atomic symbols
    v_coords : ndarray
        Solvent coordinates
    """
    print(f"Solute ({config.molecules.mol1_name}):", u_sym)
    print(f"  Coordinates:\n{u_coords}")
    print(f"Solvent ({config.molecules.mol2_name}):", v_sym)
    print(f"  Coordinates:\n{v_coords}")


def print_grid_info(grid: dict, coords: np.ndarray, dV: np.ndarray) -> None:
    """Print basic grid information.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary with metadata
    coords : ndarray
        Grid point coordinates
    dV : ndarray
        Volume elements
    """
    grid_type = grid['grid_type']
    print(f"Grid type: {grid_type}")
    
    # Print grid-type specific info
    if grid_type == "layered_cavity":
        print(f"Lebedev order: {grid['lebedev_order']}")
        print(f"Number of layers: {len(grid.get('radii', []))}")
    elif grid_type == "qc_grid":
        print(f"Radial points: {grid.get('n_radial', 'N/A')}")
        print(f"Max radius: {grid.get('r_max', 'N/A')} bohr")
        lebedev_degree = grid.get("lebedev_degree")
        if lebedev_degree is not None:
            print(f"Lebedev degree: {lebedev_degree}")
    
    print(f"Total grid points: {coords.shape[0]:,}")
    print(
        f"dV stats: min={dV.min():.4e}, "
        f"mean={dV.mean():.4e}, max={dV.max():.4e}, "
        f"sum={dV.sum():.4e}"
    )


def print_grid_diagnostics(coords: np.ndarray, dV: np.ndarray, 
                          layers_numbering: np.ndarray, radii: np.ndarray) -> None:
    """Print comprehensive grid quality diagnostics.
    
    Parameters
    ----------
    coords : ndarray
        Grid point coordinates (N, 3)
    dV : ndarray
        Volume elements (N,)
    layers_numbering : ndarray
        Layer index for each point
    radii : ndarray
        Radial positions of layers
    """
    from scipy.spatial import cKDTree
    
    # Volume element statistics
    print("\nVolume Elements (dV):")
    print(f"  Total sum:      {dV.sum():.6e} bohr³")
    print(f"  Mean:           {dV.mean():.6e} bohr³")
    print(f"  Std:            {dV.std():.6e} bohr³")
    print(f"  Min:            {dV.min():.6e} bohr³")
    print(f"  Max:            {dV.max():.6e} bohr³")
    print(f"  Max/Min ratio:  {dV.max() / dV.min():.2f}")
    
    # Spatial distribution
    radial_distances = np.linalg.norm(coords, axis=1)
    print(f"\nRadial Distribution:")
    print(f"  Mean radius:    {radial_distances.mean():.4f} bohr")
    print(f"  Std radius:     {radial_distances.std():.4f} bohr")
    print(f"  Min radius:     {radial_distances.min():.4f} bohr")
    print(f"  Max radius:     {radial_distances.max():.4f} bohr")
    
    # Point spacing analysis (nearest neighbor distances)
    n_points = coords.shape[0]
    if n_points > 10000:
        # Sample for speed
        sample_size = min(10000, n_points)
        sample_idx = np.random.choice(n_points, size=sample_size, replace=False)
        coords_sample = coords[sample_idx]
        layers_sample = layers_numbering[sample_idx]
        print(f"\n  Subsampling {sample_size:,} / {n_points:,} points for spacing analysis...")
    else:
        coords_sample = coords
        layers_sample = layers_numbering
    
    tree = cKDTree(coords_sample)
    distances, _ = tree.query(coords_sample, k=2, workers=-1)
    nearest_neighbor_dists = distances[:, 1]
    
    print(f"\nNearest Neighbor Spacing:")
    print(f"  Mean:           {nearest_neighbor_dists.mean():.6f} bohr")
    print(f"  Std:            {nearest_neighbor_dists.std():.6f} bohr")
    print(f"  Min:            {nearest_neighbor_dists.min():.6f} bohr")
    print(f"  Max:            {nearest_neighbor_dists.max():.6f} bohr")
    print(f"  Max/Min ratio:  {nearest_neighbor_dists.max() / nearest_neighbor_dists.min():.2f}")
    
    # Per-layer spacing analysis
    print(f"\nPer-Layer Spacing Analysis:")
    for i, radius in enumerate(radii[:5]):
        layer_mask = (layers_sample == i)
        if np.sum(layer_mask) > 0:
            layer_nn = nearest_neighbor_dists[layer_mask]
            print(f"  Layer {i:02d} (r={radius:.2f}): "
                  f"mean={layer_nn.mean():.6f}, std={layer_nn.std():.6f}, "
                  f"min={layer_nn.min():.6f}, max={layer_nn.max():.6f}")
    if len(radii) > 5:
        print(f"  ... ({len(radii) - 5} more layers)")
    
    # Quality checks
    print(f"\nGrid Quality Checks:")
    dV_variation = dV.std() / dV.mean()
    spacing_variation = nearest_neighbor_dists.std() / nearest_neighbor_dists.mean()
    print(f"  dV coefficient of variation:      {dV_variation:.4f} "
          f"{'✓' if dV_variation < 0.5 else '⚠ (high variation)'}")
    print(f"  Spacing coefficient of variation: {spacing_variation:.4f} "
          f"{'✓' if spacing_variation < 0.5 else '⚠ (high variation)'}")


def print_memory_estimate(n_grid_points: int, n_orientations: int) -> None:
    """Print memory usage estimates.
    
    Parameters
    ----------
    n_grid_points : int
        Number of grid points
    n_orientations : int
        Number of orientations
    """
    bytes_per_double = 8
    
    # Grid arrays (coords, dV)
    grid_memory_bytes = 4 * n_grid_points * bytes_per_double
    grid_memory_gb = grid_memory_bytes / (1024**3)
    
    # Working arrays (u, h, c, gamma)
    working_memory_bytes = 4 * n_orientations * n_grid_points * bytes_per_double
    working_memory_gb = working_memory_bytes / (1024**3)
    
    total_memory_gb = grid_memory_gb * 1.5 + working_memory_gb * 22
    
    print(f"Grid arrays (coords, dV): {grid_memory_gb:10.3f} GB  "
          f"({n_grid_points:,} points × 4 arrays)")
    print(f"Working array (each):     {working_memory_gb:10.3f} GB  "
          f"({n_grid_points:,} × {n_orientations} orient × 4 arrays)")
    print(f"Total (estimated):        {total_memory_gb:10.3f} GB")


def print_potential_diagnostics(u_grid: np.ndarray, layers_xyz: Optional[list] = None) -> None:
    """Print potential diagnostics.
    
    Parameters
    ----------
    u_grid : ndarray
        Potential grid
    layers_xyz : list, optional
        List of layer coordinates for per-layer analysis
    """
    print(f"Potential shape: {u_grid.shape}")
    print(f"Potential range: [{np.min(u_grid):.6f}, {np.max(u_grid):.6f}] Hartree")
    print(f"Potential mean: {np.mean(u_grid):.6f} Hartree")
    print(f"Potential std: {np.std(u_grid):.6f} Hartree")
    print(f"Number of repulsive points (u > 0): {np.sum(u_grid > 0):,} / {u_grid.size:,}")
    print(f"Number of attractive points (u < 0): {np.sum(u_grid > 0):,} / {u_grid.size:,}")
    
    n_extreme = np.sum(np.abs(u_grid) > 0.1)
    if n_extreme > 0:
        print(f"\n⚠ WARNING: {n_extreme:,} points have |u| > 0.1 Hartree")
        print(f"  This might cause numerical instability in the solver.")


def print_solution_diagnostics(h_sol: np.ndarray, c_sol: np.ndarray) -> None:
    """Print solution diagnostics.
    
    Parameters
    ----------
    h_sol : ndarray
        Total correlation function
    c_sol : ndarray
        Direct correlation function
    """
    print(f"Solution shapes: h_sol={h_sol.shape}, c_sol={c_sol.shape}")
    print(f"h_sol statistics: min={np.min(h_sol):.6f}, max={np.max(h_sol):.6f}, "
          f"mean={np.mean(h_sol):.6f}")
    print(f"c_sol statistics: min={np.min(c_sol):.6f}, max={np.max(c_sol):.6f}, "
          f"mean={np.mean(c_sol):.6f}")
    
    # Check for extreme values
    h_threshold = 10.0
    c_threshold = 10.0
    
    extreme_h_mask = np.abs(h_sol) > h_threshold
    extreme_c_mask = np.abs(c_sol) > c_threshold
    n_extreme_h = np.sum(extreme_h_mask)
    n_extreme_c = np.sum(extreme_c_mask)
    
    if n_extreme_h > 0 or n_extreme_c > 0:
        print(f"\n⚠ WARNING: Extreme values detected!")
        print(f"  Points with |h| > {h_threshold}: {n_extreme_h} / {h_sol.size} "
              f"({100*n_extreme_h/h_sol.size:.2f}%)")
        print(f"  Points with |c| > {c_threshold}: {n_extreme_c} / {c_sol.size} "
              f"({100*n_extreme_c/c_sol.size:.2f}%)")
    else:
        print("\n✓ All values within reasonable bounds")


def print_solver_status(converged: bool, h_sol: np.ndarray, c_sol: np.ndarray, 
                       dG_solv: float) -> None:
    """Print final solver status.
    
    Parameters
    ----------
    converged : bool
        Whether solver converged
    h_sol : ndarray
        Total correlation function
    c_sol : ndarray
        Direct correlation function
    dG_solv : float
        Solvation free energy (kcal/mol)
    """
    if converged:
        print("\n" + "="*100)
        print("SOLVER COMPLETED SUCCESSFULLY")
        print("="*100)
    else:
        print("\n" + "="*100)
        print("SOLVER DID NOT CONVERGE (returning last iteration)")
        print("="*100)
    
    print(f"  h(r) range: [{np.min(h_sol):.6f}, {np.max(h_sol):.6f}]")
    print(f"  c(r) range: [{np.min(c_sol):.6f}, {np.max(c_sol):.6f}]")
    print(f"  g(r) = 1+h(r) range: [{np.min(1 + h_sol):.6f}, {np.max(1 + h_sol):.6f}]")
    if np.isfinite(dG_solv):
        print(f"  ΔG_solv: {dG_solv:.6e} kcal/mol")
    else:
        print(f"  ΔG_solv: not computed (non-finite values)")
    print("="*100)


def summarize_layers(layers_xyz: list, dV: np.ndarray, radii: np.ndarray) -> None:
    """Print layer-by-layer breakdown.
    
    Parameters
    ----------
    layers_xyz : list
        List of coordinate arrays for each layer
    dV : ndarray
        Volume elements
    radii : ndarray
        Layer radii
    """
    print("\nLayer-by-layer breakdown:")
    start = 0
    for i, (radius, xyz_layer) in enumerate(zip(radii, layers_xyz)):
        stop = start + xyz_layer.shape[0]
        dV_layer = dV[start:stop]
        print(f"  Layer {i:02d} @ r = {radius:.2f} bohr -> {xyz_layer.shape[0]:,} pts")
        print(
            f"    dV stats: min={dV_layer.min():.4e}, "
            f"mean={dV_layer.mean():.4e}, max={dV_layer.max():.4e}, "
            f"sum={dV_layer.sum():.4e}"
        )
        start = stop
