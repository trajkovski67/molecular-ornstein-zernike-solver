# MOZ Solver

Molecular Ornstein-Zernike (MOZ) solver for computing liquid structure and solvation properties using robust nonlinear equation solvers.

## Installation

### Prerequisites

For optimal performance, install the FFTW library (optional but recommended):

**Ubuntu/Debian:**
```bash
sudo apt-get install libfftw3-dev
```

**macOS (Homebrew):**
```bash
brew install fftw
```

**Windows:**
Download precompiled binaries from [FFTW website](http://www.fftw.org/install/windows.html)

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If `pyfftw` installation fails, the code will automatically fall back to `numpy.fft` with a performance warning. All other functionality will work correctly.

Alternatively, using conda (includes FFTW):
```bash
conda install -c conda-forge numpy scipy tblite pyfftw qc-grid tqdm matplotlib
```

## Quick Start

### Using the Optimized Solver (RECOMMENDED) 🚀

**NEW: 3-5x faster with automatic configuration!**

```bash
python examples/use_optimized_solver.py
```

This demonstrates the new **auto-configuration system** that:
- Analyzes your problem difficulty automatically
- Recommends the best solver and parameters
- Gets you optimal performance with one function call

**Or use in your code:**
```python
from moz.solver_utils import auto_configure_solver

# One line to get the best solver for your problem!
solver, method, params = auto_configure_solver(
    u_grid, beta, rho, dx, dV, has_orientations=False
)
h, c = getattr(solver, method)(**params)
```

### Using the Standard Workflow

```bash
python main.py
```

The workflow:
1. Load molecular structures from `data/*.xyz`
2. Generate 3D spatial grid
3. Sample interaction potential (with caching!)
4. Compute Boltzmann-averaged effective potential
5. Solve MOZ-HNC equations
6. Save correlation functions to `output/`

## Solvation Free-Energy Functionals

Closures now ship with matched free-energy estimators so you can retrieve a
solvation free energy directly from the solver:

```python
from moz.free_energy import compute_dG_solv

h, c, dG = solver.solve(max_iter=2000, tol=1e-8)
print(f"ΔG_solv = {dG:.6e} kT")

# Manual recomputation (if you modify h/c)
dG_manual = compute_dG_solv(solver.closure.name, h, c, rho=config.thermo.density, dr=dV)
```

Key details:
- `dr` is the integration volume element (`dx**3` on Cartesian grids).
- `h` and `c` should have the same shape as the potential grid (3D or 4D with
  orientations). The integration sums over all axes.
- PY defaults to the HNC functional; set `py_compressibility=True` to request
  the compressibility-route estimate (non-variational).
- KH follows the same piecewise rule as the closure, with numerically safe
  `log1p` handling near `h → -1`.

See `examples/solvation_free_energy.py` for a minimal end-to-end script.

## Enabling full-coupling OZ algebra in the Wigner backend

If you are running the SO(3)/Wigner angular backend and want the coupled OZ
solve (matrix form in coefficient space), set `oz_mode="dense"`.

```python
from moz.solver_modular import MOZSolver

solver = MOZSolver(
    u_cart,
    beta=1.0,
    rho=0.1,
    dx=0.25,
    dV=0.25**3,
    angular_backend="wigner",
    rotors=rotors,
    lmax=2,
    oz_mode="dense",  # <- enables full coupled OZ blocks per ell
)
h, c, dG = solver.solve(max_iter=200, tol=1e-8)
```

If you use `main.py`, change `wigner_oz_mode` from `"diagonal"` to
`"dense"` before calling `run_moz_hnc(...)`.

Stability tips:
- For KH (and other closures near `h → -1`), pass a small positive `log_epsilon` to
  `compute_dG_solv` to guard `log1p` and keep the integrand finite.
- When experimenting with PY's compressibility route, treat the result as
  diagnostic only (it is non-variational and may differ from the HNC default).

**💡 See [SOLVER_IMPROVEMENTS.md](SOLVER_IMPROVEMENTS.md) for performance details and usage guide!**
