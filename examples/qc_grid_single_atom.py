"""Minimal qc-grid example for a single atom.

This script shows how to build a Becke–Lebedev molecular grid with user-defined
radial cutoff, number of radial nodes, and Lebedev angular degree.  Only the
coordinates (``molgrid.points``) and weights (``molgrid.weights``) are exported
for downstream solvers.
"""

import numpy as np

from moz.grid import make_qc_becke_grid


def main():
    # User controls
    r_max = 6.0  # bohr
    n_radial = 12  # MidPoint nodes
    lebedev_degree = 77
    rtransform_m = 0.1

    centers = np.array([[0.0, 0.0, 0.0]])
    atomic_numbers = np.array([1])  # Single hydrogen atom

    molgrid = make_qc_becke_grid(
        centers=centers,
        atomic_numbers=atomic_numbers,
        r_max=r_max,
        n_radial=n_radial,
        lebedev_degree=lebedev_degree,
        rtransform_m=rtransform_m,
    )

    coords = np.asarray(molgrid.points)
    dV = np.asarray(molgrid.weights)

    print("qc_grid example (single atom)")
    print(f"  R_max           : {r_max} bohr")
    print(f"  n_radial        : {n_radial}")
    print(f"  lebedev degree  : {lebedev_degree}")
    print(f"  Handy-Mod m     : {rtransform_m}")
    print(f"  grid points     : {coords.shape[0]}")
    print(f"  first point     : {coords[0]}")
    print(f"  first weight    : {dV[0]}")


if __name__ == "__main__":
    main()
