# Repository Guidelines

## Project Structure & Module Organization
- `moz/` holds the core solver stack: configuration schemas (`config.py`), closures and strategies (`closures.py`, `strategies.py`), the modular solver (`solver_modular.py`), potentials (`potential.py`), grids (`grid.py`, `wigner.py`), I/O (`io.py`), and plotting utilities (`plot.py`). Free-energy helpers live in `free_energy.py`.
- Top-level scripts (`main.py`, `main_*.py`) demonstrate full workflows; `examples/` contains focused scenarios (optimized solver, NUFFT benchmarks, solvation free energy).
- `data/` stores sample XYZ structures; keep new data small and text-based. `tests/` contains pytest suites. `requirements.txt` lists runtime/test dependencies. Performance notes sit in `SOLVER_IMPROVEMENTS.md`.

## Build, Test, and Development Commands
- Create an environment and install deps: `pip install -r requirements.txt` (FFTW + `pyfftw` are optional but speed up FFTs). Conda users can mirror the list via `conda install -c conda-forge ...`.
- Run the optimized showcase: `python examples/use_optimized_solver.py` (auto-configures solver/method/params). Baseline pipeline: `python main.py`.
- Quick functional checks: `python examples/solvation_free_energy.py` for specific strategies.
- Test suite: `pytest` or `pytest -k <keyword>` from repo root. Keep runs lightweight; prefer small grids in new tests.

## Coding Style & Naming Conventions
- Python 3; follow PEP 8 with 4-space indents and snake_case for modules/functions; CamelCase for classes; uppercase constants. Type hints are encouraged for new public APIs.
- Keep numerics explicit (units in comments/args) and prefer pure functions where possible. Cache paths should remain configurable via `OutputConfig`.
- Tests live under `tests/test_*.py` with functions named `test_*`. Use `pytest.warns` and `numpy.testing` where helpful for numerical tolerances.

## Testing Guidelines
- Cover new solver modes, closures, and free-energy paths with deterministic fixtures (small grids/arrays to keep CI fast).
- Validate both values and stability (e.g., finite outputs near singularities, convergence behavior, warning paths).
- Include a minimal example of expected usage in the test when adding a new configuration option or strategy switch.

## Commit & Pull Request Guidelines
- Commit messages: short, imperative summaries (e.g., “add KH stability guard”, “speed up NUFFT path”); group unrelated changes separately.
- PRs should state the problem, the approach, and test evidence (`pytest` command and result). Link relevant issues, note performance impacts (before/after timing if applicable), and attach small plots only when they clarify behavior.
- Update README or `SOLVER_IMPROVEMENTS.md` when behavior or recommended workflows change. Avoid committing large generated outputs; keep cached artifacts out of version control.
