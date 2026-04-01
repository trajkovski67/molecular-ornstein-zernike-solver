"""
Interaction Potential Sampling Module

Computes solute-solvent interaction potentials on spatial grids using quantum
chemistry methods (GFN2-xTB via tblite). Supports parallel sampling and 
Boltzmann averaging for orientational reduction.
"""

import numpy as np
import math
from scipy.spatial.transform import Rotation as R
import numexpr as ne
import os
import time
import socket
from contextlib import contextmanager

# ============================================================================== 
# PERFORMANCE OPTIMIZATION: Limit BLAS/LAPACK threading
# ==============================================================================
@contextmanager
def _single_threaded_env():
    """
    Context manager to temporarily set threading environment variables to 1.
    This helps avoid deadlocks when using fork-based multiprocessing with BLAS/LAPACK.
    """
    vars_to_set = [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",  # Set max threads to avoid numexpr errors
    ]
    old_environ = {}
    
    # Save old values and set new ones
    for k in vars_to_set:
        old_environ[k] = os.environ.get(k)
        os.environ[k] = "1"
        
    try:
        yield
    finally:
        # Restore old values
        for k, v in old_environ.items():
            if v is None:
                if k in os.environ:
                    del os.environ[k]
            else:
                os.environ[k] = v

# tblite import for quantum chemistry calculations
try:
    from tblite.interface import Structure, Calculator
    _TBLITE_AVAILABLE = True
except ImportError:
    Structure = None
    Calculator = None
    _TBLITE_AVAILABLE = False

from functools import lru_cache
from pathlib import Path
from moz.io import read_xyz, write_xyz
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from itertools import islice

try:  # Python < 3.12 compatibility
    from itertools import batched  # type: ignore
except ImportError:  # pragma: no cover - exercised indirectly via tests
    def batched(iterable, n):
        it = iter(iterable)
        while True:
            batch = tuple(islice(it, n))
            if not batch:
                return
            yield batch
import multiprocessing
import tempfile
multiprocessing.set_start_method("fork", force=True)  # or "forkserver" if fork is not allowed

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

_BOHR_PER_ANGSTROM = 1.8897259886

# Globals populated inside worker processes/threads to avoid pickling large arrays
_G_U_NUMBERS = None
_G_U_COORDS = None
_G_V_NUMBERS = None
_G_V_COORDS = None
_G_COMPLEX_NUMBERS = None
_G_E_SOLUTE = None
_G_E_SOLVENT = None
_G_ROT_MATS = None
_G_R_VECS = None
_G_U_GRID = None
_G_U_SHAPE = None
_G_U_GRID_PATH = None
_G_U_GRID_SHM = None  # Keep reference to shared memory object
_G_DISTANCE_THRESHOLD = None
_G_ENERGY_FN = None


def _call_energy_fn(energy_fn, numbers, coords, r_vec=None):
    """Call energy_fn with optional r_vec while preserving legacy signatures."""
    try:
        return energy_fn(numbers, coords, r_vec=r_vec)
    except TypeError:
        return energy_fn(numbers, coords)


def resolve_rotation_matrix(orientation, so3_grid=None) -> np.ndarray:
    """Resolve a single orientation to a rotation matrix.

    Parameters
    ----------
    orientation
        Either an integer index into ``so3_grid`` or a quaternion rotor with
        components ordered as ``(w, x, y, z)``.
    so3_grid
        Optional :class:`moz.grid.SO3Grid` providing rotor lookup for indices.
    """
    from moz.grid import rotors_to_matrices

    if isinstance(orientation, (int, np.integer)):
        if so3_grid is None:
            raise ValueError("so3_grid is required when orientation is an index")
        rotor = so3_grid.resolve_rotor(int(orientation))
    else:
        rotor = orientation
    rot_mats = rotors_to_matrices(rotor)
    if rot_mats.ndim == 2:
        return rot_mats
    return rot_mats[0]


def _resolve_rot_mats(
    euler_angles: np.ndarray | None,
    rotors,
    so3_grid=None,
) -> tuple[np.ndarray, int, np.ndarray | None]:
    """Resolve rotation matrices from Euler angles or quaternion rotors."""
    if rotors is None and so3_grid is not None:
        rotors = so3_grid.rotors
    if rotors is not None:
        from moz.grid import rotors_to_matrices

        rot_mats = rotors_to_matrices(rotors)
        return rot_mats, rot_mats.shape[0], rotors
    if euler_angles is None:
        return np.eye(3)[None, :, :], 1, None
    rot_mats = R.from_euler("zyz", euler_angles, degrees=True).as_matrix()
    return rot_mats, len(euler_angles), None

def _set_worker_globals(u_numbers, u_coords, v_numbers, v_coords, E_solute, E_solvent, rot_mats, r_vecs, u_grid_path=None, u_grid_shape=None, distance_threshold=0.75, energy_fn=None):
   """Initialize module-level globals inside worker to avoid per-task payloads."""
   global _G_U_NUMBERS, _G_U_COORDS, _G_V_NUMBERS, _G_V_COORDS
   global _G_COMPLEX_NUMBERS, _G_E_SOLUTE, _G_E_SOLVENT, _G_ROT_MATS, _G_R_VECS
   global _G_U_GRID, _G_U_SHAPE, _G_U_GRID_PATH, _G_U_GRID_SHM
   global _G_DISTANCE_THRESHOLD, _G_ENERGY_FN
   _G_U_NUMBERS = np.asarray(u_numbers, dtype=np.int64)
   _G_V_NUMBERS = np.asarray(v_numbers, dtype=np.int64)
   _G_U_COORDS = np.asarray(u_coords, dtype=np.float64)
   _G_V_COORDS = np.asarray(v_coords, dtype=np.float64)
   _G_COMPLEX_NUMBERS = np.concatenate([_G_U_NUMBERS, _G_V_NUMBERS])
   _G_E_SOLUTE = float(E_solute)
   _G_E_SOLVENT = float(E_solvent)
   _G_ROT_MATS = np.asarray(rot_mats, dtype=np.float64)
   _G_R_VECS = np.asarray(r_vecs, dtype=np.float64)
   _G_DISTANCE_THRESHOLD = float(distance_threshold)
   _G_ENERGY_FN = energy_fn if energy_fn is not None else compute_energy
   if u_grid_path is not None and u_grid_shape is not None:
      from multiprocessing import shared_memory
      _G_U_SHAPE = tuple(u_grid_shape)
      _G_U_GRID_PATH = str(u_grid_path)
      # Attach to existing shared memory segment and keep reference alive
      _G_U_GRID_SHM = shared_memory.SharedMemory(name=_G_U_GRID_PATH)
      _G_U_GRID = np.ndarray(_G_U_SHAPE, dtype=np.float64, buffer=_G_U_GRID_SHM.buf)

def _init_worker_globals(u_numbers, u_coords, v_numbers, v_coords, E_solute, E_solvent, rot_mats, r_vecs, u_grid_path, u_grid_shape, distance_threshold, energy_fn):
   """Initializer wrapper for process pools."""
   _set_worker_globals(u_numbers, u_coords, v_numbers, v_coords, E_solute, E_solvent, rot_mats, r_vecs, u_grid_path, u_grid_shape, distance_threshold, energy_fn)

def smooth_clip(x, x_min, x_max, smoothness=0.1):
   """
   Smooth clipping function using hyperbolic tangent.
   
   Instead of hard clipping at boundaries, this function smoothly transitions
   to the limits, reducing artifacts and maintaining differentiability.
   
   Parameters
   ----------
   x : array_like
       Input values to clip
   x_min, x_max : float
       Target clipping range
   smoothness : float
       Controls transition sharpness. Smaller = sharper transition (more like hard clip).
       Typical values: 0.05 to 0.2 times the range.
   
   Returns
   -------
   clipped : array_like
       Smoothly clipped values
   
   Notes
   -----
   The function uses tanh to create smooth S-curves near the boundaries:
   - For x << x_min: output ≈ x_min
   - For x >> x_max: output ≈ x_max
   - For x_min < x < x_max: output ≈ x (nearly linear in middle region)
   """
   x = np.asarray(x)
   center = 0.5 * (x_min + x_max)
   half_range = 0.5 * (x_max - x_min)
   
   # Normalize to [-1, 1] range
   x_normalized = (x - center) / half_range
   
   # Apply smooth clipping with tanh
   # The smoothness parameter controls the transition width
   scale = 1.0 / smoothness
   x_clipped = np.tanh(x_normalized * smoothness * scale) / (smoothness * scale)
   
   # Scale back to original range
   return center + x_clipped * half_range


def _normalize_potential_orientation_axis(
   u_vals: np.ndarray,
   n_orientations: int,
) -> np.ndarray:
   """Normalize 2D potential arrays to orientation-first layout.

   Cached potentials can be stored as either ``(n_orient, n_points)`` or
   ``(n_points, n_orient)`` depending on the producer version. This helper
   canonicalizes both to ``(n_orient, n_points)``.
   """
   if u_vals.ndim != 2:
      return u_vals

   if n_orientations <= 1:
      return u_vals

   if u_vals.shape[0] == n_orientations:
      return u_vals

   if u_vals.shape[1] == n_orientations:
      return np.moveaxis(u_vals, -1, 0)

   raise ValueError(
      "Unable to infer orientation axis for 2D potential array: "
      f"shape={u_vals.shape}, expected n_orientations={n_orientations}"
   )

@lru_cache(maxsize=None)
def compute_energy_cached(numbers_bytes, positions_bytes):
   """Wrapper für tblite-Aufruf mit Cache über Hash; Eingabe als bytes."""
   if not _TBLITE_AVAILABLE:
      raise ImportError("tblite is required for compute_energy_cached but is not available in this environment")
   # Wiederherstellen
   numbers = np.frombuffer(numbers_bytes, dtype=np.int64)
   positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(-1, 3)
   calc = Calculator("GFN2-xTB", numbers, positions)
   calc.set("verbosity", 0)
   # calc.set("maxiter", 100)
   try:
      res = calc.singlepoint()
   except Exception as e:
      msg = (
         "tblite singlepoint() failed; potential sampling cannot continue. "
         "Inspect the structures or retry with different parameters."
      )
      raise RuntimeError(msg) from e
   energy_au = res.get("energy")  # atomic units
   return float(energy_au)

def compute_energy(numbers, positions):
   if not _TBLITE_AVAILABLE:
      raise ImportError("tblite is required for compute_energy but is not available in this environment")
   return compute_energy_cached(numbers.tobytes(), positions.tobytes())

def place_solvent(solvent_coords, translation, rotation: R):
   """Rotate then translate the solvent coordinates."""
   rotated = rotation.apply(solvent_coords)
   return rotated + translation

def build_complex(u_numbers, u_coords, v_numbers, v_coords, translation, rotation: R):
   placed = place_solvent(v_coords, translation, rotation)
   numbers = np.concatenate([u_numbers, v_numbers])
   positions = np.vstack([u_coords, placed])
   return (numbers, positions)


def compute_interaction_at_points(
    u_numbers: np.ndarray,
    u_coords: np.ndarray,
    v_numbers: np.ndarray,
    v_coords: np.ndarray,
    translations: np.ndarray,
    *,
    euler_angles: np.ndarray | None = None,
    rotors=None,
    so3_grid=None,
    n_jobs: int | None = None,
    keepdims: bool = False,
    distance_threshold: float = 0.75,
    energy_fn=compute_energy,
) -> np.ndarray:
    """Compute tblite interaction energies on arbitrary translation points.

    Parameters
    ----------
    u_numbers, u_coords
        Solute atomic numbers and coordinates (Bohr).
    v_numbers, v_coords
        Solvent atomic numbers and coordinates (Bohr).
    translations
        Array of shape ``(N, 3)`` giving solvent translations in Bohr. Each
        translation is applied after any requested rotation.
    euler_angles
        Optional array of shape ``(n_orient, 3)`` containing ZYZ Euler angles
        in *degrees*. If omitted, a single identity orientation is used.
    rotors
        Optional quaternion rotors with shape ``(n_orient, 4)`` ordered as
        ``(w, x, y, z)``. Takes precedence over ``euler_angles``.
    so3_grid
        Optional :class:`moz.grid.SO3Grid` used for rotor lookup.
    n_jobs
        Number of worker processes for parallel execution. Use ``1`` to force a
        serial codepath without multiprocessing.
    keepdims
        If True, always keep the orientation axis (shape ``(N, n_orient)``)
        even when ``n_orient == 1``.
    distance_threshold
        Minimum allowed inter-atomic distance (same units as ``translations``).
        Configurations closer than this threshold are assigned ``NaN`` and are
        not sent to the quantum backend.
    energy_fn
        Callable with the same signature as :func:`compute_energy`, mainly used
        for testing/mocking.

    Returns
    -------
    ndarray
        Interaction energies with shape ``(N, n_orient)``. If ``n_orient`` is 1
        the result is squeezed to a 1D array of length ``N``. Values are
        ``E_complex - E_solute - E_solvent`` in Hartree. ``NaN`` entries denote
        geometries that failed distance checks or quantum evaluations.
    """

    translations = np.atleast_2d(np.asarray(translations, dtype=float))
    if translations.shape[1] != 3:
        raise ValueError("translations must have shape (N, 3)")

    rot_mats, n_orient, _ = _resolve_rot_mats(euler_angles, rotors, so3_grid)

    with _single_threaded_env():
        t_start = time.perf_counter()

        E_solute = _call_energy_fn(energy_fn, u_numbers, u_coords)
        E_solvent = _call_energy_fn(energy_fn, v_numbers, v_coords)

        N = translations.shape[0]
        u_shape = (N, n_orient)

        if n_jobs == 1:
            complex_numbers = np.concatenate([u_numbers, v_numbers])
            u_grid = np.full(u_shape, np.nan, dtype=np.float64)
            for i_trans in range(N):
                r_vec = translations[i_trans]
                for i_orient in range(n_orient):
                    rot_mat = rot_mats[i_orient]
                    placed = np.dot(v_coords, rot_mat.T) + r_vec
                    positions = np.vstack([u_coords, placed])
                    if check_min_distance(positions, threshold=distance_threshold):
                        continue
                    try:
                        E_complex = _call_energy_fn(
                            energy_fn,
                            complex_numbers,
                            positions,
                            r_vec=r_vec,
                        )
                    except (RuntimeError, Exception):
                        E_complex = np.nan
                    u_grid[i_trans, i_orient] = E_complex

            u_grid -= (E_solute + E_solvent)
            if u_grid.shape[1] == 1 and not keepdims:
                return u_grid[:, 0]
            return u_grid

        # Parallel setup
        if n_jobs is None:
            if "helium" in socket.gethostname():
                n_workers = 2
                print(f"Host is helium, limiting to {n_workers} workers")
            else:
                total_cores = multiprocessing.cpu_count()
                n_workers = max(1, int(total_cores))
                print(f"Auto-detected {total_cores} cores, using {n_workers} workers")
        else:
            n_workers = max(1, int(n_jobs))

        # Tasks: (i_trans, i_orient)
        print("Preparing task list.")
        tasks = (
            (i, j)
            for i in range(N)
            for j in range(n_orient)
        )
        total_tasks = N * n_orient

        print(f"\nComputing interaction energies for {N} points with {n_orient} orientations")
        print(f"  Total configurations: {total_tasks:,}")

        # Batching logic
        # aim for 20000 tasks per batch per worker
        target_batches_per_worker = total_tasks // (n_workers * 5000)
        min_batches_per_worker = 16
        max_batch = int(5E6)

        min_batches = min(total_tasks, n_workers * min_batches_per_worker)
        max_batch_for_balance = int(max(1, math.ceil(total_tasks / min_batches)))
        min_batch = int(min(50, max_batch_for_balance))

        desired_batches = min(total_tasks, n_workers * target_batches_per_worker)
        batch_size = int(math.ceil(total_tasks / desired_batches)) if desired_batches > 0 else 1
        batch_size = max(1, min(batch_size, max_batch))
        batch_size = min(batch_size, max_batch_for_balance)
        batch_size = max(min_batch, batch_size)

        batches = batched(tasks, batch_size)
        N_batches = math.ceil(total_tasks / batch_size)

        target_total_batches = min(total_tasks, n_workers * target_batches_per_worker)
        min_total_batches = min(total_tasks, n_workers * min_batches_per_worker)
        balance_status = "Good" if N_batches >= 2 * n_workers else "Risky (few batches for stragglers)"
        overhead_factor = total_tasks / N_batches

        print("Parallel batching: Enabled")
        print(f"  Number of workers:         {n_workers}")
        print(f"  Target batches/worker:     {target_batches_per_worker}  (target total: {target_total_batches})")
        print(f"  Min batches/worker:        {min_batches_per_worker}  (min total: {min_total_batches})")
        print(f"  Batch size:                {batch_size} tasks/batch")
        print(f"  Number of batches:         {N_batches} (total)")
        print(f"  Load balance status:       {balance_status}")
        print(f"  Estimated overhead factor: {overhead_factor:.1f}x")

        print(f"Allocating shared output grid of shape {u_shape}...")
        executor_cls = ProcessPoolExecutor

        # Use shared memory for fast in-RAM processing
        from multiprocessing import shared_memory
        nbytes = np.prod(u_shape) * np.dtype(np.float64).itemsize
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        u_grid_shared = np.ndarray(u_shape, dtype=np.float64, buffer=shm.buf)
        u_grid_shared.fill(np.nan)

        try:
            try:
                ctx = multiprocessing.get_context("fork")
            except ValueError:
                ctx = multiprocessing.get_context()

            executor_kwargs = {
                "max_workers": n_workers,
                "initializer": _init_worker_globals,
                "initargs": (u_numbers, u_coords, v_numbers, v_coords, E_solute, E_solvent, rot_mats, translations, shm.name, u_shape, distance_threshold, energy_fn),
                "mp_context": ctx,
            }

            with executor_cls(**executor_kwargs) as executor:
                print(f"\nSubmitting to workers...")

                completed_configs = 0
                progress_step = max(1, total_tasks // 20)  # ~5% increments
                next_progress = progress_step

                print(
                    "\n"
                    f"{'Progress':>20} / {'step (done/total)':<20} {'%':>5}  "
                    f"{'time (min)':>12} {'left (min)':>12}"
                )
                print(
                    f"{'-------------------':>20} / {'-------------------':>20} {'----':>5}  "
                    f"{'-----------':>12} {'-----------':>12}"
                )

                # Keep only a bounded number of futures in flight
                max_workers_attr = getattr(executor, "_max_workers", 1)
                max_inflight = 2 * max_workers_attr

                it = iter(batches)
                futures = set()
                for _ in range(max_inflight):
                    try:
                        futures.add(executor.submit(compute_interaction_batch, next(it)))
                    except StopIteration:
                        break

                while futures:
                    for future in as_completed(futures):
                        futures.remove(future)

                        batch_count = future.result()
                        completed_configs += batch_count

                        if completed_configs >= next_progress or completed_configs == total_tasks:
                            pct = 100.0 * completed_configs / total_tasks
                            elapsed = (time.perf_counter() - t_start) / 60
                            rate = completed_configs / elapsed if elapsed > 0 else 0.0
                            remaining = total_tasks - completed_configs
                            eta = remaining / rate if rate > 0 else float("inf")
                            print(f"{completed_configs:20,d} / {total_tasks:<20,d} {pct:5.1f}% {elapsed:12.1f} {eta:12.1f}")
                            while completed_configs >= next_progress:
                                next_progress += progress_step

                        # Refill: submit one new batch for each completed one
                        try:
                            futures.add(executor.submit(compute_interaction_batch, next(it)))
                        except StopIteration:
                            pass

                        break  # handle one completed future at a time for steady refill

            # Subtract monomer energies (in-place, efficient for large arrays)
            print(f"\nPost-processing results...")
            offset = E_solute + E_solvent
            ne.evaluate('u_grid_shared - offset', out=u_grid_shared)

            elapsed_min = (time.perf_counter() - t_start) / 60
            elapsed_sec = elapsed_min * 60
            print(f"\nInteraction energy computation stats:")
            print(f"  Total time (min): {elapsed_min:.1f}")
            print(f"  Total configurations: {total_tasks:,}")
            print(f"  Configs/sec: {total_tasks / elapsed_sec:.1f}")

            # Copy result from shared memory before cleanup
            if u_grid_shared.shape[1] == 1 and not keepdims:
                result = u_grid_shared[:, 0].copy()
            else:
                result = u_grid_shared.copy()
        finally:
            # Clean up shared memory
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    return result

# --- Samplingfunktion -----------------------------------------------------

def check_min_distance(coords, threshold=0.75):
   """
   solute_pos: (N_u,3)
   solvent_pos: (N_v,3)
   """
   diff = coords[:, None, :] - coords[None, :, :]  # (N_u, N_v, 3)
   dists = np.linalg.norm(diff, axis=2)  # (N_u, N_v)

   # get smallest distance from tiangle matrix without diagonal
   dists = dists[np.triu_indices_from(dists, k=1)]
   min_dist = np.nanmin(dists)

   if min_dist < threshold: return True
   else: return False

def compute_interaction_batch(batch_tasks):
   """
   Worker for compute_interaction_at_points.
   batch_tasks: list of (i_trans, i_orient)
   """
   if _G_U_NUMBERS is None or _G_ROT_MATS is None or _G_U_GRID is None or _G_R_VECS is None:
      raise RuntimeError("Worker globals not initialized; call _set_worker_globals/_init_worker_globals first.")
   
   for task in batch_tasks:
      (i_trans, i_orient) = task
      rot_mat = _G_ROT_MATS[i_orient]
      r_vec = _G_R_VECS[i_trans]
      placed = np.dot(_G_V_COORDS, rot_mat.T) + r_vec
      positions = np.vstack([_G_U_COORDS, placed])
      
      if check_min_distance(positions, threshold=_G_DISTANCE_THRESHOLD):
         E_complex = np.nan
      else:
         try:
            E_complex = _call_energy_fn(_G_ENERGY_FN, _G_COMPLEX_NUMBERS, positions, r_vec=r_vec)
         except (RuntimeError, Exception):
            E_complex = np.nan
      
      _G_U_GRID[i_trans, i_orient] = E_complex
   
   return len(batch_tasks)

def compute_u_batch(batch_tasks):
   """
   Compute a batch of potential entries in a single worker process.
   
   This significantly reduces overhead compared to submitting individual tasks.
   
   Parameters
   ----------
   batch_tasks : list
       List of tasks, each containing only indices: (ix, iy, iz, i_orient)
   
   Returns
   -------
   count : int
       Number of configurations processed (for progress tracking)
   """
   if _G_U_NUMBERS is None or _G_ROT_MATS is None or _G_U_GRID is None or _G_R_VECS is None:
      raise RuntimeError("Worker globals not initialized; call _set_worker_globals/_init_worker_globals first.")
   
   for task in batch_tasks:
      (ix, iy, iz, i_orient) = task
      rot_mat = _G_ROT_MATS[i_orient]
      r_vec = _G_R_VECS[ix, iy, iz]
      placed = np.dot(_G_V_COORDS, rot_mat.T) + r_vec
      positions = np.vstack([_G_U_COORDS, placed])
      
      # Check minimum distance between all atom pairs using existing routine
      too_close = check_min_distance(positions, threshold=_G_DISTANCE_THRESHOLD)
      
      # Skip SCF calculation for unphysical geometries
      if too_close:
         E_complex =_G_E_SOLUTE + _G_E_SOLVENT + 1.0  # Assign high penalty energy
      else:
         try:
            E_complex = _call_energy_fn(_G_ENERGY_FN, _G_COMPLEX_NUMBERS, positions, r_vec=r_vec)
         except (RuntimeError, Exception) as e:
            # SCF convergence failure or other quantum chemistry error
            print(f"Warning: tblite failed at grid point ({ix}, {iy}, {iz}), orientation {i_orient}. Assigning NaN energy.")
            E_complex = np.nan
      
      # write directly into shared grid; monomer energies subtracted later
      _G_U_GRID[ix, iy, iz, i_orient] = E_complex
   
   return len(batch_tasks)

def sample_potential_parallel_5d(
   u_numbers, u_coords,
   v_numbers, v_coords,
   r_vecs,              # shape (n_r, n_dir, 3)
   euler_angles=None,   # shape (n_orient, 3)
   rotors=None,
   so3_grid=None,
   n_workers=None,
   n_jobs=None,
   energy_fn=compute_energy):
   """
   Computes u(r, hat_r, Omega), returns array shape (n_r, n_dir, n_orient).
   Caches to output_path if matching data exists.
   
   Uses batched parallel computation to reduce overhead significantly.
   Default batch size: 0.25% of total configurations
   """
   with _single_threaded_env():
      t_start = time.perf_counter()
      n_x, n_y, n_z = r_vecs.shape[:3]
      rot_mats, n_orient, _ = _resolve_rot_mats(euler_angles, rotors, so3_grid)
      u_shape = (n_x, n_y, n_z, n_orient)
      
      # Precompute fragment energies
      E_solute = energy_fn(u_numbers, u_coords)
      E_solvent = energy_fn(v_numbers, v_coords)
      # Precompute rotation matrices once; reused inside workers
      if rot_mats is None:
         raise RuntimeError("Rotation matrices could not be resolved")

      if n_jobs == 1:
         u_grid = np.full(u_shape, np.nan, dtype=np.float64)
         complex_numbers = np.concatenate([u_numbers, v_numbers])
         distance_threshold = 0.25
         for ix, iy, iz in np.ndindex(n_x, n_y, n_z):
            r_vec = r_vecs[ix, iy, iz]
            for i_orient in range(n_orient):
               rot_mat = rot_mats[i_orient]
               placed = np.dot(v_coords, rot_mat.T) + r_vec
               positions = np.vstack([u_coords, placed])
               if check_min_distance(positions, threshold=distance_threshold):
                  continue
               try:
                  E_complex = _call_energy_fn(
                     energy_fn,
                     complex_numbers,
                     positions,
                     r_vec=r_vec,
                  )
               except (RuntimeError, Exception):
                  E_complex = np.nan
               u_grid[ix, iy, iz, i_orient] = E_complex
         u_grid -= (E_solute + E_solvent)
         return u_grid

      # Optimize worker count: quantum chemistry is memory-bound, so using fewer
      # workers can improve cache utilization and reduce contention
      if n_workers is None:
         if n_jobs is not None:
            n_workers = max(1, int(n_jobs))
         elif "helium" in socket.gethostname():
            n_workers = 2
            print(f"Host is helium, limiting to {n_workers} workers")
         else:
            total_cores = multiprocessing.cpu_count()
            # Use 75% of available cores for better memory bandwidth per worker
            n_workers = max(1, int(total_cores))
            print(f"Auto-detected {total_cores} cores, using {n_workers} workers")

      # Build task list with all grid points and orientations
      # Tasks only contain indices - workers look up coordinates from _G_R_VECS
      print("Preparing task list.")
      tasks = (
         (ix, iy, iz, i_orient)
         for ix, iy, iz in np.ndindex(n_x, n_y, n_z)
         for i_orient in range(n_orient)
      )
      N = n_x * n_y * n_z * n_orient

      print(f"\nComputing potential on {n_x}*{n_y}*{n_z} grid with {n_orient} orientations")
      print(f"  Total configurations: {N:,}")
      
      # knobs
      target_batches_per_worker = total_tasks // (n_workers * 5000)
      min_batches_per_worker = 16
      max_batch = int(5E6)

      # enforce a lower bound on number of batches to avoid idle workers (stragglers)
      min_batches = min(N, n_workers * min_batches_per_worker)
      max_batch_for_balance = int(max(1, math.ceil(N / min_batches)))  # batch_size must be <= this

      # keep your old "min 50" unless it would prevent enough batches
      min_batch = int(min(50, max_batch_for_balance))

      # aim for more batches than workers (mitigates occasional 2x-long batches)
      desired_batches = min(N, n_workers * target_batches_per_worker)
      batch_size = int(math.ceil(N / desired_batches))

      # apply bounds (overhead vs balance)
      batch_size = max(1, min(batch_size, max_batch))
      batch_size = min(batch_size, max_batch_for_balance)
      batch_size = max(min_batch, batch_size)
         
      batches = batched(tasks, batch_size)
      N_batches = math.ceil(N / batch_size)
      
      target_total_batches = min(N, n_workers * target_batches_per_worker)
      min_total_batches = min(N, n_workers * min_batches_per_worker)
      balance_status = "Good" if N_batches >= 2 * n_workers else "Risky (few batches for stragglers)"
      overhead_factor = N / N_batches

      print("Parallel batching: Enabled")
      print(f"  Number of workers:         {n_workers}")
      print(f"  Target batches/worker:     {target_batches_per_worker}  (target total: {target_total_batches})")
      print(f"  Min batches/worker:        {min_batches_per_worker}  (min total: {min_total_batches})")
      print(f"  Batch size:                {batch_size} tasks/batch")
      print(f"  Number of batches:         {N_batches} (total)")
      print(f"  Load balance status:       {balance_status}")
      print(f"  Estimated overhead factor: {overhead_factor:.1f}x")
      
      print(f"Allocating shared output grid of shape {u_shape}...")
      executor_cls = ProcessPoolExecutor
      # Allocate shared output grid (one copy for all workers) backed by a memmap
      tmp_u = tempfile.NamedTemporaryFile(prefix="u_grid_", suffix=".dat", delete=False)
      tmp_u.close()
      u_grid_shared = np.memmap(tmp_u.name, dtype=np.float64, mode="w+", shape=u_shape)
      u_grid_shared.fill(0.0)

      try:
         try:
            ctx = multiprocessing.get_context("fork")
         except ValueError:
            ctx = multiprocessing.get_context()  # fallback (e.g., platforms without fork)
         executor_kwargs = {
            "max_workers": n_workers,
            "initializer": _init_worker_globals,
            "initargs": (u_numbers, u_coords, v_numbers, v_coords, E_solute, E_solvent, rot_mats, r_vecs, tmp_u.name, u_shape, 0.25, energy_fn),
            "mp_context": ctx,
         }

         with executor_cls(**executor_kwargs) as executor:
            print(f"\nSubmitting to workers...")

            completed_configs = 0
            progress_step = max(1, N // 20)  # ~5% increments
            next_progress = progress_step

            print(
               "\n"
               f"{'Progress':>20} / {'step (done/total)':<20} {'%':>5}  "
               f"{'time (min)':>12} {'left (min)':>12}"
            )
            print(
               f"{'-------------------':>20} / {'-------------------':>20} {'----':>5}  "
               f"{'-----------':>12} {'-----------':>12}"
            )

            # Keep only a bounded number of futures in flight
            max_workers = getattr(executor, "_max_workers", 1)
            max_inflight = 2 * max_workers  # tune: 1x..4x is typical

            it = iter(batches)
            futures = set()
            for _ in range(max_inflight):
               try:
                     futures.add(executor.submit(compute_u_batch, next(it)))
               except StopIteration:
                     break

            while futures:
               for future in as_completed(futures):
                     futures.remove(future)

                     batch_count = future.result()
                     completed_configs += batch_count

                     if completed_configs >= next_progress or completed_configs == N:
                        pct = 100.0 * completed_configs / N
                        elapsed = (time.perf_counter() - t_start) / 60
                        rate = completed_configs / elapsed if elapsed > 0 else 0.0
                        remaining = N - completed_configs
                        eta = remaining / rate if rate > 0 else float("inf")
                        print(f"{completed_configs:20,d} / {N:<20,d} {pct:5.1f}% {elapsed:12.1f} {eta:12.1f}")
                        while completed_configs >= next_progress:
                           next_progress += progress_step

                     # Refill: submit one new batch for each completed one
                     try:
                        futures.add(executor.submit(compute_u_batch, next(it)))
                     except StopIteration:
                        pass

                     break  # handle one completed future at a time for steady refill

         # Subtract monomer energies once in a vectorized pass on the shared grid
         u_grid_shared[:] -= (E_solute + E_solvent)
         if hasattr(u_grid_shared, 'flush'):
            u_grid_shared.flush()

         elapsed_min = time.perf_counter() - t_start
         elapsed_sec = elapsed_min * 60
         print(f"\nPotential sampling stats:")
         print(f"  Total time (min): {elapsed_min:.1f}")
         print(f"  Total configurations: {N:,}")
         print(f"  Configs/sec: {N / elapsed_sec:.1f}")

         # Return a regular numpy array; caller doesn't need to manage shared memory
         return np.array(u_grid_shared, copy=True)
      finally:
         try:
            u_grid_shared._mmap.close()  # type: ignore[attr-defined]
         except Exception:
            pass
         try:
            os.unlink(tmp_u.name)
         except FileNotFoundError:
            pass


# ==============================================================================
# Potential Computation Pipeline Functions
# ==============================================================================

def compute_potential(config, coords: np.ndarray,
                     euler_angles_deg: np.ndarray | None,
                     u_numbers, u_coords, v_numbers, v_coords,
                     layers_xyz: list, grid: dict,
                     rotors=None,
                     so3_grid=None,
                     return_orientations: bool = False) -> np.ndarray:
    """Sample interaction potential on grid.
    
    Handles caching, computation, sanitization, and clipping of potential.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    coords : np.ndarray
        Grid coordinates
    euler_angles_deg : np.ndarray | None
        Euler angles in degrees (optional when using quaternion sampling)
    u_numbers : np.ndarray
        Solute atomic numbers
    u_coords : np.ndarray
        Solute coordinates
    v_numbers : np.ndarray
        Solvent atomic numbers
    v_coords : np.ndarray
        Solvent coordinates
    layers_xyz : list
        List of layer coordinates
    grid : dict
        Grid dictionary (for dV access)
    
    Returns
    -------
    np.ndarray | tuple[np.ndarray, np.ndarray]
        Potential grid (possibly clipped and sanitized). If
        ``return_orientations`` is True, returns a tuple
        ``(u_grid, rotors)`` where ``rotors`` are the sampled orientations.
    """
    from .io import (generate_lebedev_potential_filename, 
                     load_layered_potential, save_layered_potential)
    from .print_utils import print_section_header
    
    print_section_header("SAMPLE INTERACTION POTENTIAL")
    
    print(f"Method: {config.potential.method}")
    print(f"Interaction type: {config.potential.interaction_type}")
    print(f"Caching: {'Enabled' if config.potential.cache_enabled else 'Disabled'}")
    
    potential_file = generate_lebedev_potential_filename(config)
    u_vals = None
    potential_loaded = False
    
    if euler_angles_deg is None:
        euler_angles_deg = np.array([[0.0, 0.0, 0.0]])

    if config.output.read_potential:
        print("\nChecking for cached potential...")
        cache_exists, u_cached = load_layered_potential(
            potential_file, coords,
            euler_angles_deg if config.rotation.enabled else np.array([[0.0, 0.0, 0.0]]),
        )
        if cache_exists:
            u_vals = u_cached
            potential_loaded = True
            print(f"  Loaded cached potential from {potential_file}")
        else:
            print(f"  No compatible cache found")
    
    rotors_used = rotors
    if rotors_used is None and so3_grid is not None:
        rotors_used = so3_grid.rotors

    if u_vals is None:
        print("Computing potential...")
        u_vals = compute_interaction_at_points(
            u_numbers, u_coords, v_numbers, v_coords, coords,
            euler_angles=euler_angles_deg if config.rotation.enabled else None,
            rotors=rotors_used if config.rotation.enabled else None,
            so3_grid=so3_grid if config.rotation.enabled else None,
        )
        
        print(f"Interaction energies (hartree): "
              f"min={np.nanmin(u_vals):.6f}, mean={np.nanmean(u_vals):.6f}, "
              f"max={np.nanmax(u_vals):.6f}")
        
        # Per-layer stats (only for layered_cavity grids)
        if layers_xyz is not None:
            start = 0
            for i, xyz_layer in enumerate(layers_xyz[:10]):
                stop = start + xyz_layer.shape[0]
                layer_vals = u_vals[start:stop]
                print(f"  Layer {i:02d}: min={np.nanmin(layer_vals):.6f}, "
                      f"mean={np.nanmean(layer_vals):.6f}, max={np.nanmax(layer_vals):.6f}")
                start = stop
            if len(layers_xyz) > 10:
                print(f"  ... ({len(layers_xyz) - 10} more layers)")
    
    # Prepare for solver
    u_grid = _normalize_potential_orientation_axis(
        u_vals,
        config.rotation.n_orientations if config.rotation.enabled else 1,
    )
    
    # Handle non-finite values
    if not np.isfinite(u_grid).all():
        n_bad = np.count_nonzero(~np.isfinite(u_grid))
        finite_max = np.nanmax(np.abs(u_grid)) if np.isfinite(u_grid).any() else 1.0
        fill_value = max(10.0, 10 * finite_max)
        print(f"\n⚠ WARNING: {n_bad} non-finite potential values detected; "
              f"replacing with {fill_value:.3e}")
        u_grid = np.nan_to_num(u_grid, nan=fill_value, posinf=fill_value, neginf=-fill_value)
    
    # Save if needed
    if config.output.save_potential and not potential_loaded:
        print_section_header("SAVE POTENTIAL")
        save_layered_potential(
            potential_file, u_grid, coords,
            grid.get("dV"),
            euler_angles_deg if config.rotation.enabled else np.array([[0.0, 0.0, 0.0]]),
            config,
        )
    
    # Apply clipping
    if config.potential.has_clipping:
        print_section_header("CLIPPING POTENTIAL")
        print(f"Clipping: [{config.potential.clip_min}, {config.potential.clip_max}] Hartree")
        u_grid = smooth_clip(u_grid, config.potential.clip_min, config.potential.clip_max)
    
    if return_orientations:
        return u_grid, rotors_used
    return u_grid
