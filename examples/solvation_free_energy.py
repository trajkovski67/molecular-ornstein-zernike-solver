"""Minimal example for retrieving solvation free energy from MOZSolver."""

import numpy as np

from moz.solver_modular import MOZSolver
from moz.free_energy import K_B_HARTREE_PER_K, compute_dG_solv


def main():
    # Simple zero potential on a small grid for demonstration purposes
    shape = (8, 8, 8)
    dx = 0.5
    dV = dx ** 3
    u_cart = np.zeros(shape)

    temperature_K = 298.15
    beta = 1.0 / (K_B_HARTREE_PER_K * temperature_K)  # 1/kT
    rho = 0.01

    solver = MOZSolver(
        u_cart=u_cart,
        beta=beta,
        temperature_K=temperature_K,
        rho=rho,
        dx=dx,
        dV=dV,
        closure="HNC",
        strategy="simple",
    )

    h, c, dG_solv = solver.solve(max_iter=50, tol=1e-12, verbose=False)

    print(f"ΔG_solv from solver: {dG_solv:.6e} kcal/mol")
    print(
        "Manual recomputation: "
        f"{compute_dG_solv('HNC', h, c, rho, dV, temperature_K=temperature_K):.6e} kcal/mol"
    )


if __name__ == "__main__":
    main()
