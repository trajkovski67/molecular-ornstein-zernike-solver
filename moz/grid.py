import math
import os
from concurrent.futures import ThreadPoolExecutor
import warnings
import numpy as np
from pylebedev import PyLebedev
from typing import List, Tuple

try:
    import quaternionic
    _QUATERNIONIC_AVAILABLE = True
except ImportError:  # pragma: no cover - handled at runtime
    quaternionic = None
    _QUATERNIONIC_AVAILABLE = False


# ==============================================================================
# Becke–Lebedev Molecular Grid (qc-grid)
# ==============================================================================


def make_qc_becke_grid(
    centers: np.ndarray,
    atomic_numbers: np.ndarray,
    r_max: float,
    n_radial: int,
    lebedev_degree: int,
    r_min: float = 0.0,
    rtransform_m: float = 0.1,
):
    """Construct a Becke–Lebedev molecular grid using the ``qc-grid`` package.

    Parameters
    ----------
    centers
        Nuclear coordinates (bohr) with shape ``(n_atoms, 3)``.
    atomic_numbers
        Atomic numbers for each center.
    r_max
        Radial cutoff in bohr used in the Becke radial transform.
    n_radial
        Number of MidPoint radial nodes prior to transformation.
    lebedev_degree
        Lebedev angular degree for atomic grids.
    r_min
        Minimum radius for the Handy-Mod transform (bohr).
    rtransform_m
        Handy-Mod transform parameter (dimensionless).

    Returns
    -------
    molgrid
        The instantiated ``MolGrid`` object.
    """
    from grid.onedgrid import MidPoint
    from grid.rtransform import HandyModRTransform
    from grid.atomgrid import AtomGrid
    from grid.molgrid import MolGrid
    from grid.becke import BeckeWeights

    centers = np.asarray(centers, dtype=float)
    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (n_atoms, 3)")
    if centers.shape[0] != atomic_numbers.shape[0]:
        raise ValueError("centers and atomic_numbers must have the same length")

    r_min_val = float(r_min)
    r_max_val = float(r_max)
    if r_max_val <= 0.0:
        raise ValueError("r_max must be > 0")
    if r_min_val < 0.0 or r_min_val >= r_max_val:
        raise ValueError("r_min must satisfy 0 <= r_min < r_max")
    if n_radial <= 0:
        raise ValueError("n_radial must be > 0")
    if lebedev_degree <= 0:
        raise ValueError("lebedev_degree must be > 0")
    if rtransform_m <= 0.0:
        raise ValueError("rtransform_m must be > 0")

    oned = MidPoint(int(n_radial))
    rgrid = HandyModRTransform(
        rmin=r_min_val,
        rmax=r_max_val,
        m=float(rtransform_m),
    ).transform_1d_grid(oned)

    atomgrids = [
        AtomGrid(rgrid, degrees=[int(lebedev_degree)], center=center)
        for center in centers
    ]

    molgrid = MolGrid(
        atomic_numbers,
        atomgrids,
        BeckeWeights(),
        store=True,
    )

    _run_qc_grid_sanity_checks(molgrid, centers, r_min_val, r_max_val)

    return molgrid


def _run_qc_grid_sanity_checks(
    molgrid,
    centers: np.ndarray,
    r_min: float,
    r_max: float,
) -> None:
    points = np.asarray(molgrid.points, dtype=float)
    weights = np.asarray(molgrid.weights, dtype=float)

    if points.shape[0] != weights.shape[0]:
        raise ValueError("qc-grid points/weights size mismatch")
    if not np.all(np.isfinite(points)):
        raise ValueError("qc-grid contains non-finite point coordinates")
    if not np.all(np.isfinite(weights)):
        raise ValueError("qc-grid contains non-finite weights")

    centers = np.asarray(centers, dtype=float)
    distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    min_radii = np.min(distances, axis=1)

    if min_radii.min() < r_min - 1e-8:
        raise ValueError("qc-grid radius below r_min")
    if min_radii.max() > r_max * 1.0001:
        raise ValueError("qc-grid radius exceeds r_max")

    if hasattr(molgrid, "integrate"):
        ones = np.ones_like(weights)
        integral_constant = molgrid.integrate(ones)
        if not np.isfinite(integral_constant):
            raise ValueError("qc-grid constant integral is non-finite")
        r2 = min_radii**2
        integral_r2 = molgrid.integrate(r2)
        if not np.isfinite(integral_r2):
            raise ValueError("qc-grid r^2 integral is non-finite")

    neg_frac = np.mean(weights < 0)
    if neg_frac > 0.0:
        warnings.warn(
            f"qc-grid contains {neg_frac:.2%} negative weights",
            RuntimeWarning,
        )
from scipy.spatial import cKDTree

# ==============================================================================
# SO(3) Sampling
# ==============================================================================

def sample_uniform_so3(n, seed=None):
    """
    Generate uniformly distributed samples on SO(3) rotation group.
    
    Uses Haar measure to ensure rotational invariance.
    
    Parameters
    ----------
    n : int
        Number of samples
    seed : int, optional
        Random seed for reproducibility
    
    Returns
    -------
    ndarray
        Array of shape (n, 3) containing Euler angles [α, β, γ] in radians
        Convention: ZYZ Euler angles
    
    Notes
    -----
    Sampling algorithm:
    - α, γ uniform in [0, 2π]
    - β = arccos(1 - 2u) for u ~ U[0,1] ensures uniform distribution
    """
    rng = np.random.default_rng(seed)
    u1, u2, u3 = rng.random((3, n))
    alpha = 2 * np.pi * u1                # First rotation angle
    beta = np.arccos(1 - 2 * u2)         # Polar angle (uniform on sphere)
    gamma = 2 * np.pi * u3                # Second rotation angle
    return np.stack([alpha, beta, gamma], axis=1)  # shape (n,3)


def _radical_inverse(indices: np.ndarray, base: int) -> np.ndarray:
    """Compute the radical inverse for Halton sequence generation."""
    inv_base = 1.0 / base
    result = np.zeros_like(indices, dtype=float)
    factor = inv_base
    n = indices.copy()
    while np.any(n > 0):
        result += (n % base) * factor
        n //= base
        factor *= inv_base
    return result


def _halton_sequence(n: int, bases: tuple[int, int, int] = (2, 3, 5)) -> np.ndarray:
    """Generate a deterministic low-discrepancy Halton sequence in [0, 1)."""
    if n <= 0:
        raise ValueError("n must be > 0")
    indices = np.arange(1, n + 1, dtype=int)
    seq = np.empty((n, len(bases)), dtype=float)
    for i, base in enumerate(bases):
        seq[:, i] = _radical_inverse(indices, base)
    return seq


def rotors_to_array(rotors: np.ndarray) -> np.ndarray:
    """Return quaternion components as an array with shape (..., 4).

    The quaternion ordering is ``(w, x, y, z)`` to match ``quaternionic``.
    """
    if hasattr(rotors, "w"):
        return np.stack([rotors.w, rotors.x, rotors.y, rotors.z], axis=-1)
    arr = np.asarray(rotors, dtype=float)
    if arr.shape[-1] != 4:
        raise ValueError("rotors must have shape (..., 4) in (w, x, y, z) order")
    return arr


def rotors_to_matrices(rotors: np.ndarray) -> np.ndarray:
    """Convert rotors in (w, x, y, z) ordering to rotation matrices."""
    quat = rotors_to_array(rotors)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    rot = np.stack(
        [
            ww + xx - yy - zz,
            2 * (xy - wz),
            2 * (xz + wy),
            2 * (xy + wz),
            ww - xx + yy - zz,
            2 * (yz - wx),
            2 * (xz - wy),
            2 * (yz + wx),
            ww - xx - yy + zz,
        ],
        axis=-1,
    )
    return rot.reshape(quat.shape[:-1] + (3, 3))


def sample_rotors_so3(n_orient: int):
    """Deterministically sample SO(3) with low-discrepancy Haar-uniform rotors.

    Uses a Halton sequence (bases 2, 3, 5) mapped to the Shoemake parameterization.
    Quaternion ordering follows ``(w, x, y, z)`` as expected by ``quaternionic``.

    This mode is reproducible and low-discrepancy, but it is not a strict Haar
    quadrature for Wigner-D mode projections.
    """
    if not _QUATERNIONIC_AVAILABLE:
        raise ImportError("quaternionic is required for SO(3) rotor sampling")
    u = _halton_sequence(int(n_orient))
    u1 = u[:, 0]
    u2 = u[:, 1]
    u3 = u[:, 2]

    sqrt1 = np.sqrt(1.0 - u1)
    sqrt2 = np.sqrt(u1)
    two_pi = 2.0 * np.pi

    x = sqrt1 * np.sin(two_pi * u2)
    y = sqrt1 * np.cos(two_pi * u2)
    z = sqrt2 * np.sin(two_pi * u3)
    w = sqrt2 * np.cos(two_pi * u3)

    rotors = np.stack([w, x, y, z], axis=1)
    rotors /= np.linalg.norm(rotors, axis=1, keepdims=True)
    return quaternionic.array(rotors)


def sample_rotors_so3_random(n_orient: int, seed: int = None):
    """Randomly sample SO(3) from the Haar measure via Shoemake quaternions.

    Draws iid uniform variates and maps them through the Shoemake construction.
    Use this mode when stochastic Haar behavior is desired for Wigner-D analyses.
    """
    if not _QUATERNIONIC_AVAILABLE:
        raise ImportError("quaternionic is required for SO(3) rotor sampling")

    rng = np.random.default_rng(seed)
    u = rng.random((int(n_orient), 3))
    u1 = u[:, 0]
    u2 = u[:, 1]
    u3 = u[:, 2]

    sqrt1 = np.sqrt(1.0 - u1)
    sqrt2 = np.sqrt(u1)
    two_pi = 2.0 * np.pi

    x = sqrt1 * np.sin(two_pi * u2)
    y = sqrt1 * np.cos(two_pi * u2)
    z = sqrt2 * np.sin(two_pi * u3)
    w = sqrt2 * np.cos(two_pi * u3)

    rotors = np.stack([w, x, y, z], axis=1)
    rotors /= np.linalg.norm(rotors, axis=1, keepdims=True)
    return quaternionic.array(rotors)


class SO3Grid:
    """SO(3) orientation grid based on unit quaternions.

    Parameters
    ----------
    n_orient
        Number of sampled orientations.
    sampling_mode
        ``"deterministic"`` for reproducible low-discrepancy Halton sampling,
        or ``"haar"`` for stochastic iid Haar-random sampling.
    """

    def __init__(self, n_orient: int, sampling_mode: str = "deterministic"):
        mode = str(sampling_mode).lower()
        if mode == "deterministic":
            self._rotors = sample_rotors_so3(int(n_orient))
        elif mode == "haar":
            self._rotors = sample_rotors_so3_random(int(n_orient))
        else:
            raise ValueError(
                "Unknown SO(3) sampling_mode. Expected 'deterministic' or 'haar', "
                f"got '{sampling_mode}'"
            )
        self._rot_mats = None

    @property
    def N(self) -> int:
        return int(self._rotors.shape[0])

    @property
    def rotors(self):
        return self._rotors

    def rotation_matrices(self) -> np.ndarray:
        if self._rot_mats is None:
            self._rot_mats = rotors_to_matrices(self._rotors)
        return self._rot_mats

    def resolve_rotor(self, orientation):
        if isinstance(orientation, (int, np.integer)):
            return self._rotors[int(orientation)]
        return orientation

# ==============================================================================
# Cartesian Grid Generation
# ==============================================================================

def make_cartesian_grid(R_max, N):
    """
    Generate uniform 3D Cartesian grid for real-space calculations.

    Creates cubic grid centered at origin, suitable for FFT-based convolutions
    with explicit zero-padding (default solver behavior).

    Parameters
    ----------
    R_max : float
        Half box size in Bohr (grid spans [-R_max, R_max] in each direction)
    N : int
        Number of grid points per dimension (total: N^3 points)
    
    Returns
    -------
    x, y, z : ndarray
        1D arrays of grid coordinates (each of length N)
    dx : float
        Grid spacing in Bohr
    dV : float
        Voxel volume in Bohr^3
    
    Notes
    -----
    Grid points: r[i,j,k] = (x[i], y[j], z[k])
    Total box size: (2*R_max)^3
    For N=64, R_max=30: dx ≈ 0.94 bohr, dV ≈ 0.83 bohr^3
    """
    x = np.linspace(-R_max, R_max, N)
    dx = x[1] - x[0]  # uniform spacing
    dV = dx**3        # voxel volume for integration

    return x, x, x, dx, dV


def make_fft_cartesian_grid(R_max: float, N: int):
    """Generate a Cartesian grid that aligns with FFT assumptions.

    This variant uses a half-open interval so the grid excludes both end points
    (avoiding duplicate ±R_max) and is therefore compatible with unpadded FFTs.
    The spacing is uniform and matches the real-space box size 2*R_max.

    Parameters
    ----------
    R_max : float
        Half box size in Bohr
    N : int
        Number of grid points per dimension

    Returns
    -------
    x, y, z : ndarray
        1D arrays of grid coordinates (each of length N)
    dx : float
        Grid spacing in Bohr
    dV : float
        Voxel volume in Bohr^3
    """
    dx = 2 * R_max / N
    x = (np.arange(N) - N / 2) * dx
    dV = dx**3
    return x, x, x, dx, dV


# ==============================================================================
# Lebedev Grid Generation
# ==============================================================================


def get_lebedev_grid(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (dirs, weights) on S^2 for the requested Lebedev order."""
    leblib = PyLebedev()
    r, w = leblib.get_points_and_weights(order)
    r = np.asarray(r, dtype=float)
    w = np.asarray(w, dtype=float)
    w = (4.0 * np.pi) * w
    return r, w


def sample_directions(lebedev_order) -> tuple[np.ndarray, np.ndarray]:
    """Return (dirs, weights) on S^2 using Lebedev grids."""
    return get_lebedev_grid(lebedev_order)

# ==============================================================================
# iSwiG Grid Generation
# ==============================================================================

# Type alias for one sphere [[x, y, z], radius]
Sphere = Tuple[Tuple[float, float, float], float]

def erf_vec(x: np.ndarray) -> np.ndarray:
    """Vectorized error function implementation."""
    from scipy.special import erf
    return erf(x)

def get_iswig_grid_layer(spheres: List[Sphere], leb_order) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct an ISWIG cavity grid for the given spheres."""
    swx = 4.8
    dirs, w_nodes = sample_directions(leb_order)
    n_dirs = dirs.shape[0]
    if n_dirs == 0:
        empty = np.zeros((0,), dtype=float)
        return np.zeros((0, 3), dtype=float), empty, empty, empty, empty, empty

    xyz_list = []
    f_list = []
    numbering_list = []
    owners_list: list[np.ndarray] = []
    wnode_list: list[np.ndarray] = []
    area_list: list[np.ndarray] = []
    i = 0
    for (Ro, ao) in spheres:
        Ro = np.asarray(Ro, dtype=float)
        pts = Ro[None, :] + ao * dirs
        xyz_list.append(pts)
        # Guard against tiny/negative weights from external libraries
        safe_w = np.sqrt(np.clip(w_nodes, 1e-300, None))
        xi = swx / (max(1e-12, ao) * safe_w)
        f = np.ones((n_dirs,), dtype=float)
        for (Rk, ak) in spheres:
            if np.allclose(Rk, Ro) and ak == ao:
                continue
            Rk = np.asarray(Rk, dtype=float)
            rij = np.linalg.norm(pts - Rk[None, :], axis=1)
            rplus = xi * (ak + rij)
            rminus = xi * (ak - rij)
            f_tmp = 1.0 - 0.5 * (erf_vec(rplus) + erf_vec(rminus))
            f_tmp = np.clip(f_tmp, 0.0, 1.0)
            f *= f_tmp
        f_list.append(f)
        numbering_list.append(np.full((n_dirs,), i, dtype=int))
        i += 1
        owners_list.append(np.full((n_dirs,), len(owners_list), dtype=int))
        wnode_list.append(w_nodes.copy())
        area_list.append((ao ** 2) * w_nodes * f)
    xyz = np.vstack(xyz_list)
    f = np.concatenate(f_list)
    owners = np.concatenate(owners_list)
    wnode = np.concatenate(wnode_list)
    area = np.concatenate(area_list)
    number = np.concatenate(numbering_list)
    mask = f >= 1e-6
    xyz = xyz[mask]
    f = f[mask]
    owners = owners[mask]
    wnode = wnode[mask]
    area = area[mask]
    number = number[mask]

    return xyz, f, owners, wnode, area, number


"""
TODO: Build a routine that uses the iswig cavity layers to build a full 3d grid for the molecule; we can thus use non-uniform radial spacing (I think?)
"""


# ==============================================================================
# Layered cavity helpers
# ==============================================================================


def build_iswig_layers(
    centers: np.ndarray,
    radii: np.ndarray,
    lebedev_order: int,
    n_workers: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build iSwiG surface layers and associated surface areas.

    Parameters
    ----------
    centers
        Array of nuclear positions with shape (n_atoms, 3).
    radii
        Monotonic increasing radii (Bohr) defining the cavity layers.
    lebedev_order
        Lebedev order used to discretize each spherical surface.

    Returns
    -------
    layers_xyz, layers_area
        Lists of length ``len(radii)`` containing the surface points and
        per-point areas for each layer.
    """
    layers_xyz: list[np.ndarray] = []
    layers_area: list[np.ndarray] = []
    layers_numbering: list[np.ndarray] = []

    spheres = [((float(c[0]), float(c[1]), float(c[2])), float(r)) for r in radii for c in centers]
    n_atoms = centers.shape[0]
    slice_spheres = [
        spheres[idx * n_atoms : (idx + 1) * n_atoms] for idx in range(len(radii))
    ]

    def _build_layer(layer_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xyz, _, _, _, area, numbering = get_iswig_grid_layer(
            slice_spheres[layer_idx], lebedev_order
        )
        if xyz.shape[0] == 0:
            raise RuntimeError(f"Empty iSwiG layer at radius {radii[layer_idx]}")
        numbering = np.full(xyz.shape[0], layer_idx, dtype=int)
        return xyz, area, numbering

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    if n_workers > 1 and len(radii) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            for xyz, area, numbering in executor.map(_build_layer, range(len(radii))):
                layers_xyz.append(xyz)
                layers_area.append(area)
                layers_numbering.append(numbering)
    else:
        for layer_idx in range(len(radii)):
            xyz, area, numbering = _build_layer(layer_idx)
            layers_xyz.append(xyz)
            layers_area.append(area)
            layers_numbering.append(numbering)

    return layers_xyz, layers_area, layers_numbering


def frustum_volume(A1: np.ndarray, A2: np.ndarray, h: float) -> np.ndarray:
    """Volume of a frustum using the areas of its two bases and height."""
    return (h / 3.0) * (A1 + A2 + np.sqrt(A1 * A2))


def compute_dV_cutcone(
    layers_xyz: list[np.ndarray],
    layers_area: list[np.ndarray],
    radii: np.ndarray,
) -> np.ndarray:
    """Assign deterministic voxel volumes for layered cavities.

    Each layer receives the volume of frustums connecting it to adjacent layers:
    
    - Layer 0: single frustum extending to midpoint between r0 and r1
    - Layer L-1: single frustum extending to midpoint between r(L-2) and r(L-1)
    - Interior layers: sum of two half-frustums connecting to neighbors above/below
    
    The frustum connects the current layer's area to the nearest-neighbor area
    on each adjacent layer, ensuring proper volume partition.
    """
    L = len(radii)
    if L < 2:
        raise ValueError("Need at least 2 layers.")
    if np.any(np.diff(radii) <= 0):
        raise ValueError("radii must be strictly increasing.")

    # Build KD-trees only for adjacent layers as needed (lazy construction)
    trees = [None] * L
    def get_tree(l):
        if trees[l] is None:
            trees[l] = cKDTree(layers_xyz[l])
        return trees[l]
    
    dV_layers: list[np.ndarray] = []

    for l in range(L):
        xyz_l = layers_xyz[l]
        A_l = layers_area[l]

        if l == 0:
            # Lower frustum: from r=0 to midpoint between r0 and r1
            h_up = 0.5 * (radii[1] + radii[0])
            _, idx_up = get_tree(1).query(xyz_l, workers=-1)
            A_up = layers_area[1][idx_up]
            dV = frustum_volume(A_l, A_up, h_up)

        elif l == L - 1:
            # Upper frustum: from midpoint between r(L-2) and r(L-1) to r(L-1)
            h_down = 0.5 * (radii[L - 1] - radii[L - 2])
            _, idx_low = get_tree(L - 2).query(xyz_l, workers=-1)
            A_low = layers_area[L - 2][idx_low]
            dV = frustum_volume(A_low, A_l, h_down)

        else:
            # Interior: sum two half-frustums (down to l-1, up to l+1)
            h_down = 0.5 * (radii[l] - radii[l - 1])
            h_up = 0.5 * (radii[l + 1] - radii[l])

            _, idx_low = get_tree(l - 1).query(xyz_l, workers=-1)
            _, idx_up = get_tree(l + 1).query(xyz_l, workers=-1)

            A_low = layers_area[l - 1][idx_low]
            A_up = layers_area[l + 1][idx_up]

            dV_down = frustum_volume(A_low, A_l, h_down)
            dV_up = frustum_volume(A_l, A_up, h_up)
            dV = dV_down + dV_up

        dV_layers.append(dV)

    return np.concatenate(dV_layers, axis=0)


def scale_to_pi_domain(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale point cloud so its maximum radius maps to π for FINUFFT."""
    rmax = np.max(np.linalg.norm(xyz, axis=1))
    if rmax <= 0:
        raise ValueError("Degenerate xyz.")
    s = np.pi / rmax
    return xyz * s, s


# ==============================================================================
# Grid Setup Pipeline Functions
# ==============================================================================

def setup_grid(config, centers: np.ndarray, atomic_numbers: np.ndarray = None, verbose: bool = True) -> dict:
    """Generate or load grid (layered cavity or qc-grid).
    
    Handles caching of grid data to HDF5 files for faster reloading.
    Supports both layered_cavity and qc_grid types.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    centers : np.ndarray
        Nuclear coordinates for grid centering
    atomic_numbers : np.ndarray, optional
        Atomic numbers (required for qc_grid type)
    verbose : bool
        Print progress messages
    
    Returns
    -------
    dict
        Grid dictionary containing coords, dV, layers, etc.
    """
    from .io import generate_lebedev_grid_filename, load_layered_grid, save_layered_grid
    from .config import (
        create_grid_from_config,
        create_layered_grid_from_config,
        create_qc_grid_from_config,
    )
    
    grid_type = config.grid.grid_type
    
    # Validate inputs based on grid type
    if grid_type == "qc_grid" and atomic_numbers is None:
        raise ValueError("atomic_numbers required for qc_grid type")
    
    if verbose:
        from .print_utils import print_section_header, print_grid_info
        if grid_type == "layered_cavity":
            print_section_header("GENERATE LAYERED CAVITY GRID")
        elif grid_type == "qc_grid":
            print_section_header("GENERATE QC-GRID (BECKE-LEBEDEV)")
        else:
            print_section_header(f"GENERATE {grid_type.upper()} GRID")
    
    grid = None
    grid_loaded = False
    
    # For layered_cavity, use existing caching infrastructure
    if grid_type in {"cartesian", "fft_cartesian"}:
        if verbose:
            print("Computing Cartesian grid from configuration...")
        grid = create_grid_from_config(config)
    elif grid_type == "layered_cavity":
        grid_file = generate_lebedev_grid_filename(config)
        
        if config.output.read_potential:
            if verbose:
                print("\nChecking for cached grid...")
            cache_exists, grid_cached = load_layered_grid(grid_file, config, centers)
            if cache_exists:
                grid = grid_cached
                grid_loaded = True
                if verbose:
                    print(f"  Loaded cached grid from {grid_file}")
            else:
                if verbose:
                    print(f"  No compatible cache found")
        
        if grid is None:
            if verbose:
                print("Computing grid from configuration...")
            grid = create_layered_grid_from_config(config, centers)
        
        if not grid_loaded and config.output.save_potential:
            if verbose:
                print("\nSaving grid cache...")
            save_layered_grid(grid_file, grid, centers, config)
    
    elif grid_type == "qc_grid":
        # For qc_grid, always regenerate (typically fast with qc-grid library)
        # Could add caching in future if needed
        if verbose:
            print("Computing qc-grid from configuration...")
        grid = create_qc_grid_from_config(config, centers, atomic_numbers)
    
    else:
        raise ValueError(f"Unsupported grid_type for setup_grid: {grid_type}")
    
    if verbose:
        coords = grid["coords"]
        dV = grid["dV"]
        print_grid_info(grid, coords, dV)
    
    return grid


def diagnose_grid(grid: dict, coords: np.ndarray, dV: np.ndarray,
                 layers_numbering: np.ndarray = None, verbose: bool = True) -> None:
    """Run comprehensive grid quality diagnostics.
    
    Supports both layered_cavity and qc_grid types.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary
    coords : np.ndarray
        Grid coordinates
    dV : np.ndarray
        Volume elements
    layers_numbering : np.ndarray, optional
        Layer indices (required for layered_cavity, not used for qc_grid)
    verbose : bool
        Print diagnostics
    """
    if not verbose:
        return
    
    from .print_utils import print_section_header, print_grid_diagnostics
    
    grid_type = grid.get("grid_type", "unknown")
    
    print_section_header("GRID QUALITY DIAGNOSTICS")
    
    if grid_type == "layered_cavity":
        if layers_numbering is None:
            raise ValueError("layers_numbering required for layered_cavity diagnostics")
        radii = grid.get("radii")
        if radii is None:
            raise ValueError("radii not found in grid dictionary")
        print_grid_diagnostics(coords, dV, layers_numbering, radii)
    
    elif grid_type == "qc_grid":
        # For qc_grid, print basic statistics
        print(f"Grid type: {grid_type}")
        print(f"Number of points: {len(coords)}")
        print(f"Total volume: {np.sum(dV):.4f} bohr³")
        print(f"\nVolume element statistics:")
        print(f"  Min dV: {np.min(dV):.6e} bohr³")
        print(f"  Max dV: {np.max(dV):.6e} bohr³")
        print(f"  Mean dV: {np.mean(dV):.6e} bohr³")
        print(f"  Std dV: {np.std(dV):.6e} bohr³")
        
        r_norms = np.linalg.norm(coords, axis=1)
        print(f"\nRadial distribution:")
        print(f"  Min r: {np.min(r_norms):.4f} bohr")
        print(f"  Max r: {np.max(r_norms):.4f} bohr")
        print(f"  Mean r: {np.mean(r_norms):.4f} bohr")
    
    else:
        print(f"Grid type '{grid_type}' - no specific diagnostics implemented")
        print(f"Number of points: {len(coords)}")
        print(f"Total volume: {np.sum(dV):.4f} bohr³")
