"""Plotting utilities for MOZ solver visualization."""

import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from pathlib import Path


def plot_radial_profiles(coords: np.ndarray, h_sol: np.ndarray, c_sol: np.ndarray,
                        output_dir: str = "output",
                        show: bool = False,
                        rotation_sampling_enabled: bool = False) -> None:
    """Plot radial distribution functions.
    
    Parameters
    ----------
    coords : ndarray
        Grid point coordinates (N, 3)
    h_sol : ndarray
        Total correlation function
    c_sol : ndarray
        Direct correlation function
    output_dir : str
        Directory to save plots
    show : bool
        Whether to display plots interactively
    rotation_sampling_enabled : bool
        Whether rotational sampling is enabled in the solver configuration
    """
    import matplotlib.pyplot as plt
    
    # Compute radial distances
    #r = np.linalg.norm(coords, axis=1)
    bohr_to_angstrom = 0.52917721092 
    r = np.linalg.norm(coords, axis=1) * bohr_to_angstrom
    # Sort by radius
    sort_idx = np.argsort(r)
    r_sorted = r[sort_idx]
    h_sorted = h_sol.ravel()[sort_idx] if h_sol.ndim > 1 else h_sol[sort_idx]
    c_sorted = c_sol.ravel()[sort_idx] if c_sol.ndim > 1 else c_sol[sort_idx]
    g_sorted = 1 + h_sorted
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot h(r)
    axes[0, 0].plot(r_sorted, h_sorted, 'b-', alpha=0.6, linewidth=0.5)
    #axes[0, 0].set_xlabel('r (bohr)')
    axes[0, 0].set_xlabel('r (Å)')
    axes[0, 0].set_ylabel('h(r)')
    axes[0, 0].set_title('Total Correlation Function')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    
    # Plot c(r)
    axes[0, 1].plot(r_sorted, c_sorted, 'r-', alpha=0.6, linewidth=0.5)
    #axes[0, 1].set_xlabel('r (bohr)')
    axes[0, 1].set_xlabel('r (Å)')
    axes[0, 1].set_ylabel('c(r)')
    axes[0, 1].set_title('Direct Correlation Function')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    
    # Plot g(r) = 1 + h(r)
    if rotation_sampling_enabled:
        n_bins = min(400, max(50, int(np.sqrt(r_sorted.size))))
        bin_edges = np.linspace(r_sorted.min(), r_sorted.max(), n_bins + 1)
        bin_ids = np.digitize(r_sorted, bin_edges) - 1
        radial_mean = np.full(n_bins, np.nan)

        for idx in range(n_bins):
            mask = bin_ids == idx
            if np.any(mask):
                radial_mean[idx] = np.mean(g_sorted[mask])

        valid = np.isfinite(radial_mean)
        r_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        axes[1, 0].plot(r_centers[valid], radial_mean[valid], 'g-', alpha=0.9, linewidth=1.5)
    else:
        axes[1, 0].plot(r_sorted, g_sorted, 'g-', alpha=0.6, linewidth=0.5)
    #axes[1, 0].set_xlabel('r (bohr)')
    axes[1, 0].set_xlabel('r (Å)')
    axes[1, 0].set_ylabel('g(r)')
    axes[1, 0].set_title('Radial Distribution Function')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=1, color='k', linestyle='--', linewidth=0.5)
    axes[1, 0].set_ylim(bottom=0)
    
    # Plot γ(r) = h(r) - c(r)
    gamma_sorted = h_sorted - c_sorted
    axes[1, 1].plot(r_sorted, gamma_sorted, 'm-', alpha=0.6, linewidth=0.5)
    #axes[1, 1].set_xlabel('r (bohr)')
    axes[1, 1].set_xlabel('r (Å)')
    axes[1, 1].set_ylabel('γ(r)')
    axes[1, 1].set_title('Indirect Correlation Function')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
   
   # --- limit to 0–20 Å ---

    for ax in axes.flat:
        ax.set_xlim(0.0, 15.0)
        ax.set_xticks(np.arange(0.0, 15.1, 2.0))
    

    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path / "radial_profiles.png", dpi=150, bbox_inches='tight')
    print(f"  Saved radial profiles to {output_path / 'radial_profiles.png'}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_3d_scatter(coords: np.ndarray, values: np.ndarray, 
                   title: str = "3D Distribution",
                   output_dir: str = "output",
                   filename: str = "3d_scatter.png",
                   show: bool = False,
                   interactive: bool = False) -> None:
    """Create 3D scatter plot of solution.
    
    Parameters
    ----------
    coords : ndarray
        Grid point coordinates (N, 3)
    values : ndarray
        Values to plot (N,)
    title : str
        Plot title
    output_dir : str
        Directory to save plots
    filename : str
        Output filename
    show : bool
        Whether to display plot interactively
    interactive : bool
        Use plotly for interactive visualization
    """
    if interactive:
        try:
            import plotly.graph_objects as go
            
            # Subsample for performance
            if len(coords) > 50000:
                sample_idx = np.random.choice(len(coords), size=50000, replace=False)
                coords_plot = coords[sample_idx]
                values_plot = values.ravel()[sample_idx] if values.ndim > 1 else values[sample_idx]
            else:
                coords_plot = coords
                values_plot = values.ravel() if values.ndim > 1 else values
            
            fig = go.Figure(data=[go.Scatter3d(
                x=coords_plot[:, 0],
                y=coords_plot[:, 1],
                z=coords_plot[:, 2],
                mode='markers',
                marker=dict(
                    size=2,
                    color=values_plot,
                    colorscale='RdBu',
                    colorbar=dict(title=title),
                    showscale=True,
                )
            )])
            
            fig.update_layout(
                title=title,
                scene=dict(
                    xaxis_title='X (bohr)',
                    yaxis_title='Y (bohr)',
                    zaxis_title='Z (bohr)',
                ),
                width=900,
                height=700,
            )
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            html_file = output_path / filename.replace('.png', '.html')
            fig.write_html(str(html_file))
            print(f"  Saved interactive 3D plot to {html_file}")
            
            if show:
                fig.show()
                
        except ImportError:
            print("  Plotly not available, falling back to matplotlib")
            interactive = False
    
    if not interactive:
        from mpl_toolkits.mplot3d import Axes3D
        
        # Subsample for performance
        if len(coords) > 10000:
            sample_idx = np.random.choice(len(coords), size=10000, replace=False)
            coords_plot = coords[sample_idx]
            values_plot = values.ravel()[sample_idx] if values.ndim > 1 else values[sample_idx]
        else:
            coords_plot = coords
            values_plot = values.ravel() if values.ndim > 1 else values
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            coords_plot[:, 0],
            coords_plot[:, 1],
            coords_plot[:, 2],
            c=values_plot,
            cmap='RdBu',
            s=1,
            alpha=0.6
        )
        
        ax.set_xlabel('X (bohr)')
        ax.set_ylabel('Y (bohr)')
        ax.set_zlabel('Z (bohr)')
        ax.set_title(title)
        
        plt.colorbar(scatter, ax=ax, label=title)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path / filename, dpi=150, bbox_inches='tight')
        print(f"  Saved 3D scatter to {output_path / filename}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)


def plot_layer_profiles(layers_xyz: list, values: np.ndarray, radii: np.ndarray,
                       title: str = "Layer Profiles",
                       output_dir: str = "output",
                       show: bool = False) -> None:
    """Plot per-layer profiles.
    
    Parameters
    ----------
    layers_xyz : list
        List of coordinate arrays for each layer
    values : ndarray
        Values for all points
    radii : ndarray
        Layer radii
    title : str
        Plot title
    output_dir : str
        Directory to save plots
    show : bool
        Whether to display plot
    """
    BOHR_TO_ANG = 0.529177  # Å per bohr
    fig, ax = plt.subplots(figsize=(10, 6))
    
    start = 0
    layer_means = []
    layer_stds = []
    
    for i, xyz_layer in enumerate(layers_xyz):
        stop = start + xyz_layer.shape[0]
        layer_vals = values.ravel()[start:stop] if values.ndim > 1 else values[start:stop]
        
        layer_means.append(np.mean(layer_vals))
        layer_stds.append(np.std(layer_vals))
        start = stop
    
    #ax.errorbar(radii, layer_means, yerr=layer_stds, fmt='o-', capsize=3, alpha=0.7)
    #ax.set_xlabel('Radius (bohr)')
    
    # --- convert radii to angstroms ---
    
    radii_ang = radii * BOHR_TO_ANG
    ax.errorbar(radii_ang, layer_means, yerr=layer_stds, fmt='o-', capsize=3, alpha=0.7)
    ax.set_xlabel('Radius (Å)')
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)

    # --- limit to 0–20 Å ---

    ax.set_xlim(0.0, 20.0)

    # --- increase tick density ---
    major_ticks = np.arange(0, 21, 2)     # every 2 Å
    minor_ticks = np.arange(0, 20.5, 0.5) # every 0.5 Å

    ax.set_xticks(major_ticks)
    ax.set_xticks(minor_ticks, minor=True)
    ax.tick_params(axis='x', which='major', length=6)
    ax.tick_params(axis='x', which='minor', length=3)
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path / f"{title.lower().replace(' ', '_')}.pdf", 
                dpi=150, bbox_inches='tight')
    print(f"  Saved layer profiles to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
