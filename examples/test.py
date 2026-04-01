import numpy as np
import matplotlib.pyplot as plt

# --- import your grid builder exactly ---
from moz.grid import make_qc_becke_grid
from moz.io import read_xyz, atom_number_from_symbol


def build_and_plot_radial_density(
    xyz_file,
    r_max=30.0,
    n_radial=1000,
    lebedev_degree=77,
    r_min=0.0,
    rtransform_m=0.1,
    n_bins=300,
):
    """
    Build qc-grid exactly like MOZ code and plot radial point density.
    """

    # --- read molecule ---
    symbols, coords = read_xyz(xyz_file)
    atomic_numbers = np.array(
        [atom_number_from_symbol(s) for s in symbols], dtype=int
    )

    # --- build qc-grid ---
    molgrid = make_qc_becke_grid(
        centers=coords,
        atomic_numbers=atomic_numbers,
        r_max=r_max,
        n_radial=n_radial,
        lebedev_degree=lebedev_degree,
        r_min=r_min,
        rtransform_m=rtransform_m,
    )

    # --- extract grid coordinates ---
    # molgrid.coords has shape (N, 3)
    coords_all = np.asarray(molgrid.coords, dtype=float)
    r = np.linalg.norm(coords_all, axis=1)

    # --- histogram: number of points vs radius ---
    bins = np.linspace(0.0, r_max, n_bins + 1)
    counts, edges = np.histogram(r, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # --- normalize to density per dr (optional) ---
    dr = edges[1] - edges[0]
    density = counts / dr

    # --- plot ---
    plt.figure(figsize=(7, 4))
    plt.plot(centers, density, lw=2)
    plt.xlabel("r  [bohr]")
    plt.ylabel("Number of grid points per bohr")
    plt.title(
        f"Radial grid-point density\n"
        f"lebedev={lebedev_degree}, n_radial={n_radial}, r_min={r_min}"
    )
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- diagnostics ---
    r_peak = centers[np.argmax(density)]
    print(f"Peak point-density at r ≈ {r_peak:.2f} bohr")
    print(f"Total grid points: {len(r)}")


# ---------------------------------------------------------------------
# Example usage (Argon)
# ---------------------------------------------------------------------

if __name__ == "__main__":
    build_and_plot_radial_density(
        xyz_file="Ar.xyz",      # your Argon XYZ
        r_max=30.0,
        n_radial=1000,
        lebedev_degree=77,
        r_min=0.0,
        rtransform_m=0.1,
        n_bins=400,
    )
