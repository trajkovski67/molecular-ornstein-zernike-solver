"""
Input/Output Module

Handles file I/O operations for molecular structures and coordinate transformations.
Supports XYZ format with automatic unit conversion between Angstroms and Bohr.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# Conversion factor: 1 Bohr = 0.52917721092 Angstrom
ANGSTROM_TO_BOHR = 1.0 / 0.52917721092

def read_xyz(path):
    """
    Read molecular geometry from XYZ file.
    
    Automatically converts coordinates from Angstroms to Bohr (atomic units).
    
    Parameters
    ----------
    path : str
        Path to XYZ file
    
    Returns
    -------
    symbols : list of str
        Element symbols (e.g., ['H', 'H', 'O'])
    coords : ndarray
        Atomic coordinates in Bohr, shape (n_atoms, 3)
    
    Notes
    -----
    XYZ format:
        Line 1: number of atoms
        Line 2: comment/title line
        Lines 3+: symbol x y z (coordinates in Angstroms)
    """
    with open(path) as f:
        lines = f.readlines()
    
    nat = int(lines[0])  # Number of atoms
    coords = []
    symbols = []
    
    # Parse atom lines (skip first two header lines)
    for line in lines[2:2+nat]:
        parts = line.split()
        symbols.append(parts[0])
        # Convert Angstrom → Bohr
        coords.append([float(p) * ANGSTROM_TO_BOHR for p in parts[1:4]])
    
    return symbols, np.array(coords)

def write_xyz(symbols, coords, path, comment="complex"):
    """
    Write molecular geometry to XYZ file.
    
    Automatically converts coordinates from Bohr to Angstroms for output.
    
    Parameters
    ----------
    symbols : list of str
        Element symbols
    coords : ndarray
        Atomic coordinates in Bohr, shape (n_atoms, 3)
    path : str
        Output file path
    comment : str, optional
        Comment line (default: "complex")
    
    Notes
    -----
    Output coordinates are in Angstroms (standard XYZ convention).
    """
    BOHR_TO_ANGSTROM = 0.52917721092
    
    with open(path, "w") as f:
        f.write(f"{len(symbols)}\n{comment}\n")
        for sym, c in zip(symbols, coords):
            # Convert Bohr → Angstrom
            c = np.array(c) * BOHR_TO_ANGSTROM
            f.write(f"{sym} {c[0]:.8f} {c[1]:.8f} {c[2]:.8f}\n")

# --- Utility ----------------------------------------------------------------

_ELEMENT_SYMBOLS = {
   "H": 1,  "He": 2,  "Li": 3,  "Be": 4,  "B": 5,   "C": 6,   "N": 7,   "O": 8,
   "F": 9,  "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,  "S": 16,
   "Cl": 17,"Ar": 18, "K": 19,  "Ca": 20, "Sc": 21, "Ti": 22, "V": 23,  "Cr": 24,
   "Mn": 25,"Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32,
   "As": 33,"Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39,  "Zr": 40,
   "Nb": 41,"Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48,
   "In": 49,"Sn": 50, "Sb": 51, "Te": 52, "I": 53,  "Xe": 54, "Cs": 55, "Ba": 56,
   "La": 57,"Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64,
   "Tb": 65,"Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72,
   "Ta": 73,"W": 74,  "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
   "Tl": 81,"Pb": 82, "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87, "Ra": 88,
   "Ac": 89,"Th": 90, "Pa": 91, "U": 92,  "Np": 93, "Pu": 94, "Am": 95, "Cm": 96,
   "Bk": 97,"Cf": 98, "Es": 99, "Fm": 100,"Md": 101,"No": 102,"Lr": 103,"Rf": 104,
   "Db": 105,"Sg": 106,"Bh": 107,"Hs": 108,"Mt": 109,"Ds": 110,"Rg": 111,"Cn": 112,
   "Nh": 113,"Fl": 114,"Mc": 115,"Lv": 116,"Ts": 117,"Og": 118,
}

def atom_number_from_symbol(sym: str) -> int:
   """
   Return the atomic number for a given element symbol. Case-insensitive,
   accepts standard one- and two-letter symbols. Raises KeyError if unknown.
   """
   if not isinstance(sym, str):
      raise TypeError("Element symbol must be a string")
   s = sym.strip().capitalize()
   # handle cases like 'CL' -> 'Cl', 'he' -> 'He'
   if len(s) > 1:
      s = s[0].upper() + s[1:].lower()
   if s in _ELEMENT_SYMBOLS:
      return _ELEMENT_SYMBOLS[s]
   raise KeyError(f"Unknown element symbol: '{sym}'")


def load_molecules(config, translate_to_com: bool = True):
    """
    Load molecular structures from configuration and prepare for MOZ solver.
    
    Reads XYZ files, converts atomic symbols to numbers, and optionally
    translates coordinates so center of mass is at origin.
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object with molecule file paths
    translate_to_com : bool
        If True, translate molecule coordinates so COM is at (0,0,0)
    
    Returns
    -------
    tuple
        (u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers, centers)
        - u_sym: solute element symbols
        - u_coords: solute coordinates (bohr), COM-centered if requested
        - u_numbers: solute atomic numbers
        - v_sym: solvent element symbols
        - v_coords: solvent coordinates (bohr), COM-centered if requested
        - v_numbers: solvent atomic numbers
        - centers: solute coordinates (for grid centering)
    """
    # Load solute (molecule 1)
    u_sym, u_coords = read_xyz(config.molecules.mol1_file)
    u_numbers = np.array([atom_number_from_symbol(s) for s in u_sym])
    
    # Load solvent (molecule 2)
    v_sym, v_coords = read_xyz(config.molecules.mol2_file)
    v_numbers = np.array([atom_number_from_symbol(s) for s in v_sym])
    
    # Translate to center of mass if requested
    if translate_to_com:
        # Compute COM for solute
        # Assuming equal masses for simplicity (can be refined with actual atomic masses)
        u_com = np.mean(u_coords, axis=0)
        u_coords = u_coords - u_com
        
        # Compute COM for solvent
        v_com = np.mean(v_coords, axis=0)
        v_coords = v_coords - v_com
    
    # Use solute coordinates as centering points for grid
    centers = u_coords
    
    return u_sym, u_coords, u_numbers, v_sym, v_coords, v_numbers, centers


# ==============================================================================
# HDF5 I/O FUNCTIONS
# ==============================================================================

def save_solver_hdf5(filename, h_sol, c_sol, u_grid, grid_coords, 
                     euler_angles, config=None, system_params=None, metadata=None):
    """
    Save MOZ solver results and system data to HDF5 file.
    
    Creates a hierarchical structure with groups for system, grid, potential,
    and solution data. All arrays are compressed using gzip.
    
    Parameters
    ----------
    filename : str
        Output HDF5 file path (e.g., 'output/ar_system.h5')
    h_sol : ndarray
        Total correlation function h(r), shape (n_orient, Nx, Ny, Nz)
    c_sol : ndarray
        Direct correlation function c(r), shape (n_orient, Nx, Ny, Nz)
    u_grid : ndarray
        Potential energy grid u(r), shape (n_orient, Nx, Ny, Nz)
    grid_coords : dict
        Dictionary with keys 'x', 'y', 'z' containing 1D grid arrays
    euler_angles : ndarray
        Euler angles (alpha, beta, gamma), shape (n_orient, 3)
    config : MOZConfig, optional
        Complete MOZ configuration object (preferred over system_params/metadata)
    system_params : dict, optional
        Legacy: System parameters with keys 'solvent', 'solute', 'temperature', etc.
    metadata : dict, optional
        Legacy: Additional metadata (solver settings, convergence info, etc.)
    
    File Structure
    --------------
    /system/
        - attributes: mol1, mol2, temperature, beta, rho, n_orient (from config)
    /grid/
        - datasets: x, y, z (1D coordinate arrays)
        - attributes: dx, dy, dz, dV, shape, grid_type, r_max, n_points
    /rotation/
        - dataset: euler_angles
        - attributes: enabled, n_theta, n_phi, n_gamma, n_orientations
    /potential/
        - dataset: u (4D array: n_orient x Nx x Ny x Nz)
        - attributes: method, interaction_type, statistics
    /solution/
        - dataset: h, c, gamma, g (4D arrays)
        - attributes: statistics
    /solver/
        - attributes: closure, strategy, mixing, depth, tolerance, etc.
    /config/
        - attributes: full configuration stored as JSON strings
    
    Examples
    --------
    Using config object (preferred):
    >>> save_solver_hdf5('output/ar_ar.h5', h_sol, c_sol, u_grid,
    ...                  {'x': x, 'y': y, 'z': z}, euler_angles, config=config)
    
    Using legacy dicts:
    >>> system_params = {'solvent': 'Ar', 'temperature': 298.15, ...}
    >>> save_solver_hdf5('ar_system.h5', h_sol, c_sol, u_grid, 
    ...                  {'x': x, 'y': y, 'z': z}, euler_angles, 
    ...                  system_params=system_params)
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py not installed. Install with: pip install h5py")
    
    import datetime
    import json
    from dataclasses import asdict
    
    with h5py.File(filename, 'w') as f:
        # File-level attributes
        f.attrs['created'] = datetime.datetime.now().isoformat()
        f.attrs['format_version'] = '2.0'  # Updated to v2 with config support
        f.attrs['code'] = 'MOZ Solver'
        
        # ======================================================================
        # SYSTEM GROUP (from MoleculeConfig + ThermodynamicConfig)
        # ======================================================================
        system = f.create_group('system')
        if config is not None:
            system.attrs['mol1_file'] = config.molecules.mol1_file
            system.attrs['mol2_file'] = config.molecules.mol2_file
            system.attrs['mol1_name'] = config.molecules.mol1_name
            system.attrs['mol2_name'] = config.molecules.mol2_name
            system.attrs['temperature_K'] = config.thermo.temperature
            system.attrs['beta_hartree_inv'] = config.thermo.beta
            system.attrs['rho_per_bohr3'] = config.thermo.density
            system.attrs['n_orientations'] = config.rotation.n_orientations
        elif system_params is not None:
            # Legacy support
            system.attrs['solvent'] = system_params.get('solvent', system_params.get('mol1', 'unknown'))
            system.attrs['solute'] = system_params.get('solute', system_params.get('mol2', 'unknown'))
            system.attrs['temperature_K'] = system_params['temperature']
            system.attrs['beta_hartree_inv'] = system_params['beta']
            system.attrs['rho_per_bohr3'] = system_params['rho']
            system.attrs['n_orientations'] = system_params['n_orient']
        
        # ======================================================================
        # GRID GROUP (from GridConfig)
        # ======================================================================
        grid = f.create_group('grid')
        x = grid_coords['x']
        y = grid_coords['y']
        z = grid_coords['z']
        
        grid.create_dataset('x', data=x, compression='gzip', compression_opts=9)
        grid.create_dataset('y', data=y, compression='gzip', compression_opts=9)
        grid.create_dataset('z', data=z, compression='gzip', compression_opts=9)
        
        # Grid attributes
        grid.attrs['shape'] = [len(x), len(y), len(z)]
        dx_val = float(x[1] - x[0]) if len(x) > 1 else 0.0
        dy_val = float(y[1] - y[0]) if len(y) > 1 else 0.0
        dz_val = float(z[1] - z[0]) if len(z) > 1 else 0.0
        grid.attrs['dx_bohr'] = dx_val
        grid.attrs['dy_bohr'] = dy_val
        grid.attrs['dz_bohr'] = dz_val
        grid.attrs['dV_bohr3'] = float(dx_val * dy_val * dz_val)
        grid.attrs['box_size_bohr'] = [float(x[-1] - x[0]), 
                                       float(y[-1] - y[0]), 
                                       float(z[-1] - z[0])]
        
        if config is not None:
            grid.attrs['grid_type'] = config.grid.grid_type
            grid.attrs['r_max'] = config.grid.r_max
            grid.attrs['n_points'] = config.grid.n_points
        
        # ======================================================================
        # ROTATION GROUP (from RotationalSamplingConfig)
        # ======================================================================
        rotation = f.create_group('rotation')
        rotation.create_dataset('euler_angles', data=euler_angles,
                               compression='gzip', compression_opts=9)
        rotation.attrs['n_orientations'] = euler_angles.shape[0]
        
        if config is not None:
            rotation.attrs['enabled'] = config.rotation.enabled
            rotation.attrs['n_theta'] = config.rotation.n_theta
            rotation.attrs['n_phi'] = config.rotation.n_phi
            rotation.attrs['n_gamma'] = config.rotation.n_gamma
        
        # ======================================================================
        # POTENTIAL GROUP (from PotentialConfig)
        # ======================================================================
        potential = f.create_group('potential')
        potential.create_dataset('u', data=u_grid, compression='gzip', compression_opts=9)
        
        # Potential statistics
        potential.attrs['u_min_hartree'] = float(np.min(u_grid))
        potential.attrs['u_max_hartree'] = float(np.max(u_grid))
        potential.attrs['u_mean_hartree'] = float(np.mean(u_grid))
        potential.attrs['u_std_hartree'] = float(np.std(u_grid))
        
        if config is not None:
            potential.attrs['method'] = config.potential.method
            potential.attrs['interaction_type'] = config.potential.interaction_type
            if config.potential.clip_min is not None:
                potential.attrs['clip_min'] = config.potential.clip_min
            if config.potential.clip_max is not None:
                potential.attrs['clip_max'] = config.potential.clip_max
        
        # ======================================================================
        # SOLUTION GROUP
        # ======================================================================
        solution = f.create_group('solution')
        solution.create_dataset('h', data=h_sol, compression='gzip', compression_opts=9)
        solution.create_dataset('c', data=c_sol, compression='gzip', compression_opts=9)
        
        # Compute and store derived quantities
        gamma_sol = h_sol - c_sol
        g_sol = 1.0 + h_sol
        solution.create_dataset('gamma', data=gamma_sol, compression='gzip', compression_opts=9)
        solution.create_dataset('g', data=g_sol, compression='gzip', compression_opts=9)
        
        # Solution statistics
        solution.attrs['h_min'] = float(np.min(h_sol))
        solution.attrs['h_max'] = float(np.max(h_sol))
        solution.attrs['h_mean'] = float(np.mean(h_sol))
        solution.attrs['c_min'] = float(np.min(c_sol))
        solution.attrs['c_max'] = float(np.max(c_sol))
        solution.attrs['c_mean'] = float(np.mean(c_sol))
        solution.attrs['g_min'] = float(np.min(g_sol))
        solution.attrs['g_max'] = float(np.max(g_sol))
        
        # ======================================================================
        # SOLVER GROUP (from SolverConfig)
        # ======================================================================
        if config is not None:
            solver_group = f.create_group('solver')
            solver_group.attrs['closure'] = config.solver.closure
            solver_group.attrs['strategy'] = config.solver.strategy
            solver_group.attrs['mixing'] = config.solver.mixing
            solver_group.attrs['depth'] = config.solver.depth
            solver_group.attrs['bootstrap_mixing'] = config.solver.bootstrap_mixing
            solver_group.attrs['max_iter'] = config.solver.max_iter
            solver_group.attrs['tolerance'] = config.solver.tolerance
            solver_group.attrs['print_every'] = config.solver.print_every
        
        # ======================================================================
        # CONFIG GROUP (store full config as JSON)
        # ======================================================================
        if config is not None:
            config_group = f.create_group('config')
            config_group.attrs['molecule_config'] = json.dumps(asdict(config.molecules))
            config_group.attrs['grid_config'] = json.dumps(asdict(config.grid))
            config_group.attrs['rotation_config'] = json.dumps(asdict(config.rotation))
            config_group.attrs['potential_config'] = json.dumps(asdict(config.potential))
            config_group.attrs['solver_config'] = json.dumps(asdict(config.solver))
            config_group.attrs['thermo_config'] = json.dumps(asdict(config.thermo))
            config_group.attrs['output_config'] = json.dumps(asdict(config.output))
        
        # ======================================================================
        # METADATA GROUP (legacy support)
        # ======================================================================
        if metadata is not None:
            meta = f.create_group('metadata')
            for key, value in metadata.items():
                # Handle different types appropriately
                if isinstance(value, (int, float, str, bool)):
                    meta.attrs[key] = value
                elif isinstance(value, np.ndarray):
                    meta.create_dataset(key, data=value)
                else:
                    meta.attrs[key] = str(value)
    
    print(f"Saved solver data to {filename}")
    print(f"  File size: {_get_file_size_mb(filename):.2f} MB")


def load_solver_hdf5(filename):
    """
    Load MOZ solver results and system data from HDF5 file.
    
    Parameters
    ----------
    filename : str
        Input HDF5 file path
    
    Returns
    -------
    data : dict
        Dictionary containing all loaded data:
        - 'h': h(r) array
        - 'c': c(r) array
        - 'gamma': gamma(r) array
        - 'g': g(r) array
        - 'u': potential u(r) array
        - 'grid': dict with 'x', 'y', 'z' arrays
        - 'euler_angles': orientation angles
        - 'system': dict with system parameters
        - 'metadata': dict with additional info (if present)
    
    Examples
    --------
    >>> data = load_solver_hdf5('ar_system.h5')
    >>> h_sol = data['h']
    >>> rho = data['system']['rho_per_bohr3']
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py not installed. Install with: pip install h5py")
    
    data = {}
    
    with h5py.File(filename, 'r') as f:
        # Load system parameters
        system_attrs = dict(f['system'].attrs)
        data['system'] = system_attrs
        
        # Load grid
        data['grid'] = {
            'x': f['grid/x'][:],
            'y': f['grid/y'][:],
            'z': f['grid/z'][:]
        }
        data['grid_attrs'] = dict(f['grid'].attrs)
        
        # Load potential
        data['u'] = f['potential/u'][:]
        data['euler_angles'] = f['potential/euler_angles'][:]
        data['potential_attrs'] = dict(f['potential'].attrs)
        
        # Load solution
        data['h'] = f['solution/h'][:]
        data['c'] = f['solution/c'][:]
        data['gamma'] = f['solution/gamma'][:]
        data['g'] = f['solution/g'][:]
        data['solution_attrs'] = dict(f['solution'].attrs)
        
        # Load metadata if present
        if 'metadata' in f:
            meta = {}
            for key in f['metadata'].attrs:
                meta[key] = f['metadata'].attrs[key]
            for key in f['metadata'].keys():
                meta[key] = f['metadata'][key][:]
            data['metadata'] = meta
        
        # File-level info
        data['file_info'] = dict(f.attrs)
    
    print(f"Loaded solver data from {filename}")
    print(f"  System: {data['system']['solvent']}")
    print(f"  Grid: {data['grid_attrs']['shape']}")
    print(f"  Orientations: {data['system']['n_orientations']}")
    
    return data


def _get_file_size_mb(filename):
    """Get file size in MB."""
    import os
    return os.path.getsize(filename) / (1024 * 1024)


def load_initial_guess(config, grid_coords, euler_angles):
    """
    Load initial guess for h and c from previous solution or checkpoint file.
    Automatically finds the most recent file (final solution or checkpoint).
    
    Parameters
    ----------
    config : MOZConfig
        Configuration object
    grid_coords : dict
        Dictionary with 'x', 'y', 'z' arrays
    euler_angles : ndarray
        Euler angles array
    
    Returns
    -------
    tuple
        (h_init, c_init) if successful, (None, None) if not found or incompatible
    """
    import os
    import glob
    import numpy as np
    
    # Look for both final solution and checkpoint files
    solution_file = f"{config.output.output_dir}/moz_solution_{config.system_name}.h5"
    checkpoint_pattern = f"{config.output.output_dir}/moz_state_{config.system_name}_iter*.h5"
    
    # Find all candidate files
    candidates = []
    if os.path.exists(solution_file):
        candidates.append(solution_file)
    candidates.extend(glob.glob(checkpoint_pattern))
    
    if not candidates:
        print(f"  No previous solution or checkpoint files found")
        return None, None
    
    # Find the most recent file by modification time
    most_recent_file = max(candidates, key=os.path.getmtime)
    
    # Extract iteration number if it's a checkpoint file
    file_type = "final solution"
    if "moz_state_" in most_recent_file:
        import re
        match = re.search(r'iter(\d+)', most_recent_file)
        if match:
            file_type = f"checkpoint (iteration {int(match.group(1))})"
    
    try:
        import h5py
        
        with h5py.File(most_recent_file, 'r') as f:
            # Check grid compatibility
            x_file = f['grid/x'][:]
            y_file = f['grid/y'][:]
            z_file = f['grid/z'][:]
            
            x_match = np.allclose(x_file, grid_coords['x'])
            y_match = np.allclose(y_file, grid_coords['y'])
            z_match = np.allclose(z_file, grid_coords['z'])
            
            if not (x_match and y_match and z_match):
                print(f"  Grid mismatch in {os.path.basename(most_recent_file)} - cannot use as initial guess")
                return None, None
            
            # Check orientation compatibility
            euler_file = f['rotation/euler_angles'][:]
            if not np.allclose(euler_file, euler_angles):
                print(f"  Orientation mismatch in {os.path.basename(most_recent_file)} - cannot use as initial guess")
                return None, None
            
            # Load h and c
            h_init = f['solution/h'][:]
            c_init = f['solution/c'][:]
            
        print(f"✓ Loaded initial guess from {file_type}:")
        print(f"  File: {os.path.basename(most_recent_file)}")
        print(f"  h shape: {h_init.shape}, range: [{np.min(h_init):.6f}, {np.max(h_init):.6f}]")
        print(f"  c shape: {c_init.shape}, range: [{np.min(c_init):.6f}, {np.max(c_init):.6f}]")
        
        return h_init, c_init
        
    except Exception as e:
        print(f"✗ Error loading initial guess from {os.path.basename(most_recent_file)}: {e}")
        return None, None


def save_solver_state(filename, iteration, h_current, c_current, u_grid, 
                      grid_coords, euler_angles, config, residual=None):
    """
    Save current solver state during iterations (checkpoint).
    
    Parameters
    ----------
    filename : str
        Output HDF5 file path
    iteration : int
        Current iteration number
    h_current : ndarray
        Current h(r) estimate
    c_current : ndarray
        Current c(r) estimate
    u_grid : ndarray
        Potential energy grid
    grid_coords : dict
        Dictionary with 'x', 'y', 'z' arrays
    euler_angles : ndarray
        Euler angles array
    config : MOZConfig
        Configuration object
    residual : float, optional
        Current residual norm
    """
    try:
        import h5py
        import datetime
        import json
        from dataclasses import asdict
        
        with h5py.File(filename, 'w') as f:
            # File-level attributes
            f.attrs['created'] = datetime.datetime.now().isoformat()
            f.attrs['format_version'] = '2.0'
            f.attrs['code'] = 'MOZ Solver - Checkpoint'
            f.attrs['iteration'] = iteration
            if residual is not None:
                f.attrs['residual'] = float(residual)
            f.attrs['converged'] = False
            
            # System info
            system = f.create_group('system')
            system.attrs['mol1_file'] = config.molecules.mol1_file
            system.attrs['mol2_file'] = config.molecules.mol2_file
            system.attrs['temperature_K'] = config.thermo.temperature
            system.attrs['beta_hartree_inv'] = config.thermo.beta
            system.attrs['rho_per_bohr3'] = config.thermo.density
            
            # Grid
            grid = f.create_group('grid')
            grid.create_dataset('x', data=grid_coords['x'], compression='gzip', compression_opts=9)
            grid.create_dataset('y', data=grid_coords['y'], compression='gzip', compression_opts=9)
            grid.create_dataset('z', data=grid_coords['z'], compression='gzip', compression_opts=9)
            
            # Rotation
            rotation = f.create_group('rotation')
            rotation.create_dataset('euler_angles', data=euler_angles, compression='gzip', compression_opts=9)
            
            # Potential
            potential = f.create_group('potential')
            potential.create_dataset('u', data=u_grid, compression='gzip', compression_opts=9)
            
            # Current solution state
            solution = f.create_group('solution')
            solution.create_dataset('h', data=h_current, compression='gzip', compression_opts=9)
            solution.create_dataset('c', data=c_current, compression='gzip', compression_opts=9)
            gamma = h_current - c_current
            g = 1.0 + h_current
            solution.create_dataset('gamma', data=gamma, compression='gzip', compression_opts=9)
            solution.create_dataset('g', data=g, compression='gzip', compression_opts=9)
            
            # Config
            config_group = f.create_group('config')
            config_group.attrs['solver_config'] = json.dumps(asdict(config.solver))
            config_group.attrs['thermo_config'] = json.dumps(asdict(config.thermo))
            
    except Exception as e:
        print(f"Warning: Failed to save solver state: {e}")


def generate_potential_filename(molecule_config, grid_config, rotation_config, 
                                potential_config, output_dir='output'):
    """
    Generate expected potential filename from configuration.
    
    Parameters
    ----------
    molecule_config : MoleculeConfig
        Molecule configuration
    grid_config : GridConfig
        Grid configuration
    rotation_config : RotationalSamplingConfig
        Rotation configuration
    potential_config : PotentialConfig
        Potential configuration
    output_dir : str
        Output directory
    
    Returns
    -------
    str
        Expected filename for the potential file
    """
    mol1_clean = molecule_config.mol1_name.replace(' ', '_')
    mol2_clean = molecule_config.mol2_name.replace(' ', '_')
    method_clean = potential_config.method.replace(' ', '_')
    
    grid_str = f"{grid_config.n_points}x{grid_config.n_points}x{grid_config.n_points}"
    n_orient = rotation_config.n_orientations
    orient_str = f"{n_orient}orient"
    
    filename = f"{output_dir}/potential_{mol1_clean}_{mol2_clean}_{method_clean}_{grid_str}_{orient_str}.h5"
    return filename


def check_potential_cache(molecule_config, grid_config, rotation_config, 
                          potential_config, grid_coords, euler_angles, 
                          output_dir='output'):
    """
    Check if a cached potential exists and is compatible with current configuration.
    
    Parameters
    ----------
    molecule_config : MoleculeConfig
        Molecule configuration
    grid_config : GridConfig
        Grid configuration  
    rotation_config : RotationalSamplingConfig
        Rotation configuration
    potential_config : PotentialConfig
        Potential configuration
    grid_coords : dict
        Dictionary with 'x', 'y', 'z' arrays
    euler_angles : ndarray
        Expected Euler angles
    output_dir : str
        Output directory
    
    Returns
    -------
    tuple
        (exists, filename, u_grid) where:
        - exists: bool indicating if compatible cache exists
        - filename: str path to cache file (or expected path if not exists)
        - u_grid: ndarray or None (loaded potential if exists)
    """
    import os
    import numpy as np
    
    filename = generate_potential_filename(
        molecule_config, grid_config, rotation_config, 
        potential_config, output_dir
    )
    
    if not os.path.exists(filename):
        return False, filename, None
    
    # File exists - check if it's compatible
    try:
        import h5py
        
        with h5py.File(filename, 'r') as f:
            # Check grid compatibility
            x_file = f['grid/x'][:]
            y_file = f['grid/y'][:]
            z_file = f['grid/z'][:]
            
            x_match = np.allclose(x_file, grid_coords['x'])
            y_match = np.allclose(y_file, grid_coords['y'])
            z_match = np.allclose(z_file, grid_coords['z'])
            
            if not (x_match and y_match and z_match):
                print(f"⚠ Cache found but grid mismatch - will recompute")
                return False, filename, None
            
            # Check orientation compatibility
            euler_file = f['rotation/euler_angles'][:]
            if not np.allclose(euler_file, euler_angles):
                print(f"⚠ Cache found but orientation mismatch - will recompute")
                return False, filename, None
            
            # Check method compatibility
            if 'potential' in f and 'method' in f['potential'].attrs:
                method_file = f['potential'].attrs['method']
                if method_file != potential_config.method:
                    print(f"⚠ Cache found but method mismatch ({method_file} vs {potential_config.method}) - will recompute")
                    return False, filename, None
            
            # All checks passed - load the potential
            u_grid = f['potential/u'][:]
            
        return True, filename, u_grid
        
    except Exception as e:
        print(f"⚠ Error reading cache file {filename}: {e}")
        print(f"  Will recompute potential")
        return False, filename, None


def save_potential_hdf5(u_grid, grid_coords, euler_angles, 
                        molecule_config=None, grid_config=None, 
                        rotation_config=None, potential_config=None,
                        system_info=None, potential_params=None, output_dir='output'):
    """
    Save potential grid to HDF5 with automatic filename generation.
    
    Generates unique filename based on system and potential parameters:
    {output_dir}/potential_{solvent}_{solute}_{method}_{grid}_{norient}.h5
    
    Parameters
    ----------
    u_grid : ndarray
        Potential energy grid, shape (n_orient, Nx, Ny, Nz)
    grid_coords : dict
        Dictionary with keys 'x', 'y', 'z' containing 1D grid arrays
    euler_angles : ndarray
        Euler angles (alpha, beta, gamma), shape (n_orient, 3)
    molecule_config : MoleculeConfig, optional
        Molecule configuration object (preferred over system_info)
    grid_config : GridConfig, optional
        Grid configuration object
    rotation_config : RotationalSamplingConfig, optional
        Rotation configuration object
    potential_config : PotentialConfig, optional
        Potential configuration object (preferred over potential_params)
    system_info : dict, optional
        Legacy: System identification with keys 'solvent', 'solute', 'interaction'
    potential_params : dict, optional
        Legacy: Potential calculation parameters
    output_dir : str, optional
        Output directory (default: 'output')
    
    Returns
    -------
    filename : str
        Generated filename where data was saved
    
    File Structure
    --------------
    /system/
        - attributes: mol1_file, mol2_file, mol1_name, mol2_name
    /grid/
        - datasets: x, y, z
        - attributes: grid_type, r_max, n_points, shape, dx, dy, dz, dV
    /rotation/
        - dataset: euler_angles (n_orient x 3)
        - attributes: enabled, n_theta, n_phi, n_gamma, n_orientations
    /potential/
        - dataset: u (n_orient x Nx x Ny x Nz)
        - attributes: method, interaction_type, clip_min, clip_max, statistics
    /config/
        - attributes: full configuration stored as JSON strings
    
    Examples
    --------
    Using config objects (preferred):
    >>> filename = save_potential_hdf5(u_grid, grid_coords, euler_angles,
    ...                                molecule_config=config.molecules,
    ...                                grid_config=config.grid,
    ...                                rotation_config=config.rotation,
    ...                                potential_config=config.potential,
    ...                                output_dir=config.output.output_dir)
    
    Using legacy dicts:
    >>> system_info = {'solvent': 'Ar', 'solute': 'none', 'interaction': 'quantum'}
    >>> potential_params = {'method': 'tblite_GFN2', 'clip_min': -0.01}
    >>> filename = save_potential_hdf5(u_grid, grid_coords, euler_angles,
    ...                                system_info=system_info, 
    ...                                potential_params=potential_params)
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py not installed. Install with: pip install h5py")
    
    import os
    import datetime
    import json
    from dataclasses import asdict
    
    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract information from config objects or fall back to legacy dicts
    if molecule_config is not None:
        mol1_name = molecule_config.mol1_name
        mol2_name = molecule_config.mol2_name
        interaction_type = potential_config.interaction_type if potential_config else 'unknown'
    elif system_info is not None:
        mol1_name = system_info.get('solvent', 'unknown')
        mol2_name = system_info.get('solute', 'none')
        interaction_type = system_info.get('interaction', 'unknown')
    else:
        mol1_name = 'unknown'
        mol2_name = 'unknown'
        interaction_type = 'unknown'
    
    if potential_config is not None:
        method = potential_config.method
    elif potential_params is not None:
        method = potential_params.get('method', 'unknown')
    else:
        method = 'unknown'
    
    # Generate filename based on system and settings
    mol1_clean = mol1_name.replace(' ', '_')
    mol2_clean = mol2_name.replace(' ', '_')
    method_clean = method.replace(' ', '_')
    
    x = grid_coords['x']
    y = grid_coords['y']
    z = grid_coords['z']
    grid_str = f"{len(x)}x{len(y)}x{len(z)}"
    
    n_orient = euler_angles.shape[0]
    orient_str = f"{n_orient}orient"
    
    # Construct filename
    filename = f"{output_dir}/potential_{mol1_clean}_{mol2_clean}_{method_clean}_{grid_str}_{orient_str}.h5"
    
    with h5py.File(filename, 'w') as f:
        # File-level attributes
        f.attrs['created'] = datetime.datetime.now().isoformat()
        f.attrs['format_version'] = '2.0'  # Updated to v2 with config support
        f.attrs['code'] = 'MOZ Solver - Potential Generator'
        f.attrs['data_type'] = 'potential'
        
        # ======================================================================
        # SYSTEM GROUP (from MoleculeConfig)
        # ======================================================================
        system = f.create_group('system')
        if molecule_config is not None:
            system.attrs['mol1_file'] = molecule_config.mol1_file
            system.attrs['mol2_file'] = molecule_config.mol2_file
            system.attrs['mol1_name'] = molecule_config.mol1_name
            system.attrs['mol2_name'] = molecule_config.mol2_name
        elif system_info is not None:
            # Legacy support
            system.attrs['solvent'] = system_info.get('solvent', 'unknown')
            system.attrs['solute'] = system_info.get('solute', 'none')
            system.attrs['interaction'] = system_info.get('interaction', 'unknown')
        
        # ======================================================================
        # GRID GROUP (from GridConfig)
        # ======================================================================
        grid = f.create_group('grid')
        grid.create_dataset('x', data=x, compression='gzip', compression_opts=9)
        grid.create_dataset('y', data=y, compression='gzip', compression_opts=9)
        grid.create_dataset('z', data=z, compression='gzip', compression_opts=9)
        
        # Grid attributes
        grid.attrs['shape'] = [len(x), len(y), len(z)]
        dx = float(x[1] - x[0]) if len(x) > 1 else 0.0
        dy = float(y[1] - y[0]) if len(y) > 1 else 0.0
        dz = float(z[1] - z[0]) if len(z) > 1 else 0.0
        grid.attrs['dx_bohr'] = dx
        grid.attrs['dy_bohr'] = dy
        grid.attrs['dz_bohr'] = dz
        grid.attrs['dV_bohr3'] = float(dx * dy * dz)
        grid.attrs['box_size_bohr'] = [float(x[-1] - x[0]), 
                                       float(y[-1] - y[0]), 
                                       float(z[-1] - z[0])]
        
        if grid_config is not None:
            grid.attrs['grid_type'] = grid_config.grid_type
            grid.attrs['r_max'] = grid_config.r_max
            grid.attrs['n_points'] = grid_config.n_points
        
        # ======================================================================
        # ROTATION GROUP (from RotationalSamplingConfig)
        # ======================================================================
        rotation = f.create_group('rotation')
        rotation.create_dataset('euler_angles', data=euler_angles,
                               compression='gzip', compression_opts=9)
        rotation.attrs['n_orientations'] = n_orient
        
        if rotation_config is not None:
            rotation.attrs['enabled'] = rotation_config.enabled
            rotation.attrs['n_theta'] = rotation_config.n_theta
            rotation.attrs['n_phi'] = rotation_config.n_phi
            rotation.attrs['n_gamma'] = rotation_config.n_gamma
        
        # ======================================================================
        # POTENTIAL GROUP (from PotentialConfig)
        # ======================================================================
        potential = f.create_group('potential')
        potential.create_dataset('u', data=u_grid, compression='gzip', compression_opts=9)
        
        # Potential statistics
        potential.attrs['u_min_hartree'] = float(np.min(u_grid))
        potential.attrs['u_max_hartree'] = float(np.max(u_grid))
        potential.attrs['u_mean_hartree'] = float(np.mean(u_grid))
        potential.attrs['u_std_hartree'] = float(np.std(u_grid))
        potential.attrs['n_repulsive_points'] = int(np.sum(u_grid > 0))
        potential.attrs['n_attractive_points'] = int(np.sum(u_grid < 0))
        
        if potential_config is not None:
            potential.attrs['method'] = potential_config.method
            potential.attrs['interaction_type'] = potential_config.interaction_type
            if potential_config.clip_min is not None:
                potential.attrs['clip_min'] = potential_config.clip_min
            if potential_config.clip_max is not None:
                potential.attrs['clip_max'] = potential_config.clip_max
            potential.attrs['cache_enabled'] = potential_config.cache_enabled
            potential.attrs['cache_dir'] = potential_config.cache_dir
            if potential_config.n_workers is not None:
                potential.attrs['n_workers'] = potential_config.n_workers
        
        # ======================================================================
        # CONFIG GROUP (store full config as JSON)
        # ======================================================================
        config_group = f.create_group('config')
        if molecule_config is not None:
            config_group.attrs['molecule_config'] = json.dumps(asdict(molecule_config))
        if grid_config is not None:
            config_group.attrs['grid_config'] = json.dumps(asdict(grid_config))
        if rotation_config is not None:
            config_group.attrs['rotation_config'] = json.dumps(asdict(rotation_config))
        if potential_config is not None:
            config_group.attrs['potential_config'] = json.dumps(asdict(potential_config))
        
        # ======================================================================
        # PARAMETERS GROUP (legacy support)
        # ======================================================================
        if potential_params is not None:
            params = f.create_group('parameters')
            for key, value in potential_params.items():
                # Handle different types
                if value is None:
                    params.attrs[key] = 'None'
                elif isinstance(value, (int, float, str, bool)):
                    params.attrs[key] = value
                elif isinstance(value, np.ndarray):
                    params.create_dataset(key, data=value)
                else:
                    params.attrs[key] = str(value)
    
    file_size = _get_file_size_mb(filename)
    print(f"Saved potential: {filename}")
    print(f"  File size: {file_size:.2f} MB")
    
    return filename


def load_potential_hdf5(filename):
    """
    Load potential grid from HDF5 file.
    
    Parameters
    ----------
    filename : str
        Input HDF5 file path
    
    Returns
    -------
    data : dict
        Dictionary containing:
        - 'u': potential array (n_orient, Nx, Ny, Nz)
        - 'euler_angles': orientation angles (n_orient, 3)
        - 'grid': dict with 'x', 'y', 'z' arrays
        - 'grid_attrs': dict with grid metadata
        - 'system': dict with system info
        - 'parameters': dict with potential parameters
        - 'potential_attrs': dict with potential statistics
    
    Examples
    --------
    >>> data = load_potential_hdf5('output/potential_Ar_none_tblite_GFN2_32x32x32_1orient.h5')
    >>> u_grid = data['u']
    >>> method = data['parameters']['method']
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py not installed. Install with: pip install h5py")
    
    data = {}
    
    with h5py.File(filename, 'r') as f:
        # Load system info
        data['system'] = dict(f['system'].attrs)
        
        # Load grid
        data['grid'] = {
            'x': f['grid/x'][:],
            'y': f['grid/y'][:],
            'z': f['grid/z'][:]
        }
        data['grid_attrs'] = dict(f['grid'].attrs)
        
        # Load potential
        data['u'] = f['potential/u'][:]
        data['euler_angles'] = f['potential/euler_angles'][:]
        data['potential_attrs'] = dict(f['potential'].attrs)
        
        # Load parameters
        params = {}
        for key in f['parameters'].attrs:
            value = f['parameters'].attrs[key]
            # Convert 'None' string back to None
            if isinstance(value, str) and value == 'None':
                params[key] = None
            else:
                params[key] = value
        for key in f['parameters'].keys():
            params[key] = f['parameters'][key][:]
        data['parameters'] = params
        
        # File-level info
        data['file_info'] = dict(f.attrs)
    
    print(f"Loaded potential from {filename}")
    print(f"  System: {data['system']['solvent']} - {data['system']['solute']}")
    print(f"  Method: {data['parameters'].get('method', 'unknown')}")
    print(f"  Grid: {data['grid_attrs']['shape']}")
    print(f"  Orientations: {data['potential_attrs']['n_orientations']}")
    
    return data


# =============================================================================
# Layered Grid and Potential Caching Functions
# =============================================================================

def generate_lebedev_grid_filename(config, output_dir=None):
    """
    Generate cache filename for layered Lebedev grid.
    
    Parameters
    ----------
    config : MOZConfig
        MOZ configuration object
    output_dir : str, optional
        Output directory (defaults to config.output.output_dir)
    
    Returns
    -------
    str
        Expected filename for the grid cache file
    """
    import os
    if output_dir is None:
        output_dir = config.output.output_dir
    
    mol1_name = config.molecules.mol1_name
    mol2_name = config.molecules.mol2_name
    lebedev_order = config.grid.lebedev_order
    n_layers = len(config.grid.layer_radii)
    
    filename = f"grid_{mol1_name}_{mol2_name}_lebedev{lebedev_order}_layers{n_layers}.h5"
    return os.path.join(output_dir, filename)


def generate_lebedev_potential_filename(config, output_dir=None):
    """
    Generate cache filename for layered Lebedev potential matching grid naming.
    
    Parameters
    ----------
    config : MOZConfig
        MOZ configuration object
    output_dir : str, optional
        Output directory (defaults to config.output.output_dir)
    
    Returns
    -------
    str
        Expected filename for the potential cache file
    """
    import os
    if output_dir is None:
        output_dir = config.output.output_dir
    
    mol1_name = config.molecules.mol1_name
    mol2_name = config.molecules.mol2_name
    method = config.potential.method
    lebedev_order = config.grid.lebedev_order
    n_layers = len(config.grid.layer_radii)
    n_orient = config.rotation.n_orientations
    
    filename = f"potential_{mol1_name}_{mol2_name}_{method}_lebedev{lebedev_order}_layers{n_layers}_{n_orient}orient.h5"
    return os.path.join(output_dir, filename)


def generate_lebedev_checkpoint_filename(config, iteration, output_dir=None):
    """
    Generate checkpoint filename for layered Lebedev solver state.
    
    Parameters
    ----------
    config : MOZConfig
        MOZ configuration object
    iteration : int
        Current iteration number
    output_dir : str, optional
        Output directory (defaults to config.output.output_dir)
    
    Returns
    -------
    str
        Checkpoint filename
    """
    import os
    if output_dir is None:
        output_dir = config.output.output_dir
    
    mol1_name = config.molecules.mol1_name
    mol2_name = config.molecules.mol2_name
    lebedev_order = config.grid.lebedev_order
    n_layers = len(config.grid.layer_radii)
    
    filename = f"checkpoint_{mol1_name}_{mol2_name}_lebedev{lebedev_order}_layers{n_layers}_iter{iteration:06d}.npy"
    return os.path.join(output_dir, filename)


def load_layered_grid(filename, config, centers):
    """
    Load cached layered grid from HDF5 file.
    
    Parameters
    ----------
    filename : str
        Path to grid cache file
    config : MOZConfig
        MOZ configuration for validation
    centers : ndarray
        Molecular centers (n_atoms, 3) for validation
    
    Returns
    -------
    tuple
        (success, grid_dict) where:
        - success: bool indicating if compatible cache was loaded
        - grid_dict: dict or None (grid data if success)
    """
    import os
    import h5py
    import numpy as np
    import numpy as np
    import numpy as np
    import numpy as np
    from typing import Optional, Tuple
    
    if not os.path.exists(filename):
        return False, None
    
    try:
        with h5py.File(filename, "r") as f:
            # Validate configuration matches
            if f["grid"].attrs["grid_type"] != config.grid.grid_type:
                print("⚠ Grid cache found but grid_type mismatch - will recompute")
                return False, None
            
            if f["grid"].attrs["lebedev_order"] != config.grid.lebedev_order:
                print("⚠ Grid cache found but lebedev_order mismatch - will recompute")
                return False, None
            
            # Read layer_radii as dataset (not attribute) to support large layer counts
            cached_radii = f["grid/layer_radii"][:] if "grid/layer_radii" in f else f["grid"].attrs.get("layer_radii")
            if not np.allclose(cached_radii, config.grid.layer_radii):
                print("⚠ Grid cache found but layer_radii mismatch - will recompute")
                return False, None
            
            cached_centers = f["grid/centers"][:]
            if not np.allclose(cached_centers, centers):
                print("⚠ Grid cache found but molecular centers mismatch - will recompute")
                return False, None
            
            # Load grid data
            coords = f["grid/coords"][:]
            dV = f["grid/dV"][:]
            # Read layer_radii as dataset (with fallback to attribute for old files)
            radii = f["grid/layer_radii"][:] if "grid/layer_radii" in f else f["grid"].attrs["layer_radii"]
            n_layers = f["grid"].attrs["n_layers"]
            
            # Check if new optimized format exists
            if "grid/layers_concat" in f:
                # NEW OPTIMIZED FORMAT: Single read for all layers
                layers_concat = f["grid/layers_concat"]
                xyz_concat = layers_concat["xyz_concat"][:]
                area_concat = layers_concat["area_concat"][:]
                layer_indices = layers_concat["layer_indices"][:]
                
                # Reconstruct individual layer lists using indices
                layers_xyz = []
                layers_area = []
                for i in range(n_layers):
                    start_idx = layer_indices[i]
                    end_idx = layer_indices[i + 1]
                    layers_xyz.append(xyz_concat[start_idx:end_idx])
                    layers_area.append(area_concat[start_idx:end_idx])
                
                # layers_numbering can be reconstructed from indices
                layers_numbering = np.repeat(np.arange(n_layers), np.diff(layer_indices))
            else:
                # OLD FORMAT: Read individual layer datasets (legacy support)
                layer_group = f["grid/layers"]
                layers_xyz = [layer_group[f"layer_{i}/xyz"][:] for i in range(n_layers)]
                layers_area = [layer_group[f"layer_{i}/area"][:] for i in range(n_layers)]
                layers_numbering_list = [layer_group[f"layer_{i}/numbering"][:] for i in range(n_layers)]
                layers_numbering = np.concatenate(layers_numbering_list)
            
            grid = {
                "grid_type": config.grid.grid_type,
                "coords": coords,
                "dV": dV,
                "x": None,
                "y": None,
                "z": None,
                "dx": None,
                "r_grid": None,
                "radii": radii,
                "lebedev_order": config.grid.lebedev_order,
                "layers_xyz": layers_xyz,
                "layers_area": layers_area,
                "layers_numbering": layers_numbering,
            }
        
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"✓ Loaded cached grid from: {filename}")
        print(f"  Grid points: {coords.shape[0]:,}")
        print(f"  Layers: {len(layers_xyz)}")
        print(f"  File size: {file_size_mb:.2f} MB")
        return True, grid
    
    except Exception as exc:
        print(f"⚠ Error reading grid cache file {filename}: {exc}")
        print("  Will recompute grid")
        return False, None


def save_layered_grid(filename, grid, centers, config):
    """
    Save layered grid to HDF5 cache file.
    
    Parameters
    ----------
    filename : str
        Path to save grid cache file
    grid : dict
        Grid dictionary from create_layered_grid_from_config
    centers : ndarray
        Molecular centers (n_atoms, 3)
    config : MOZConfig
        MOZ configuration
    """
    import os
    import h5py
    
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    
    with h5py.File(filename, "w") as f:
        # Grid metadata
        grid_group = f.create_group("grid")
        grid_group.attrs["grid_type"] = config.grid.grid_type
        grid_group.attrs["lebedev_order"] = config.grid.lebedev_order
        grid_group.attrs["n_layers"] = len(grid["layers_xyz"])
        
        # Store layer_radii as dataset (not attribute) to avoid size limits with many layers
        grid_group.create_dataset("layer_radii", data=config.grid.layer_radii, compression="gzip", compression_opts=9)
        
        # Molecular centers (for validation)
        grid_group.create_dataset("centers", data=centers, compression="gzip", compression_opts=9)
        
        # Main grid arrays
        grid_group.create_dataset("coords", data=grid["coords"], compression="gzip", compression_opts=9)
        grid_group.create_dataset("dV", data=grid["dV"], compression="gzip", compression_opts=9)
        
        # OPTIMIZED: Store concatenated layer data for fast loading
        # This reduces I/O from O(n_layers) to O(1) operations
        layers_concat_group = grid_group.create_group("layers_concat")
        
        # Concatenate all layer arrays
        xyz_concat = np.vstack(grid["layers_xyz"])
        area_concat = np.concatenate(grid["layers_area"])
        
        # Create index array to mark layer boundaries
        layer_sizes = np.array([len(area) for area in grid["layers_area"]])
        layer_indices = np.concatenate([[0], np.cumsum(layer_sizes)])
        
        layers_concat_group.create_dataset("xyz_concat", data=xyz_concat, compression="gzip", compression_opts=9)
        layers_concat_group.create_dataset("area_concat", data=area_concat, compression="gzip", compression_opts=9)
        layers_concat_group.create_dataset("layer_indices", data=layer_indices, compression="gzip", compression_opts=9)
        layers_concat_group.attrs["total_points"] = len(area_concat)
        layers_concat_group.attrs["n_layers"] = len(grid["layers_xyz"])
    
    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    print(f"✓ Saved grid cache to: {filename}")
    print(f"  File size: {file_size_mb:.2f} MB")


def load_layered_potential(filename, coords, euler_angles):
    """
    Load cached layered potential from HDF5 file.
    
    Parameters
    ----------
    filename : str
        Path to potential cache file
    coords : ndarray
        Grid coordinates (n_points, 3) for validation
    euler_angles : ndarray
        Euler angles (n_orient, 3) for validation
    
    Returns
    -------
    tuple
        (success, u_grid) where:
        - success: bool indicating if compatible cache was loaded
        - u_grid: ndarray or None (potential data if success)
    """
    import os
    import h5py
    import numpy as np
    from typing import Optional, Tuple
    
    if not os.path.exists(filename):
        return False, None
    
    try:
        with h5py.File(filename, "r") as f:
            coords_file = f["grid/coords"][:]
            euler_file = f["rotation/euler_angles"][:]
            
            if not np.allclose(coords_file, coords):
                print("⚠ Potential cache found but coordinate mismatch - will recompute")
                return False, None
            
            if not np.allclose(euler_file, euler_angles):
                print("⚠ Potential cache found but orientation mismatch - will recompute")
                return False, None
            
            u_grid = f["potential/u"][:]
        
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"✓ Loaded cached potential from: {filename}")
        print(f"  Shape: {u_grid.shape}")
        print(f"  File size: {file_size_mb:.2f} MB")
        return True, u_grid
    
    except Exception as exc:
        print(f"⚠ Error reading potential cache file {filename}: {exc}")
        print("  Will recompute potential")
        return False, None


def save_lebedev_checkpoint(filename, h_current, config):
    """
    Save lightweight checkpoint of solver state (h only) for layered Lebedev grids.
    
    Uses uncompressed .npy format for maximum I/O speed.
    
    Parameters
    ----------
    filename : str
        Path to save checkpoint file (will be saved as .npy)
    h_current : ndarray
        Current h(r) estimate
    config : MOZConfig
        MOZ configuration
    """
    import os
    import numpy as np
    import json
    
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    
    # Change extension to .npy for fast uncompressed binary
    npy_filename = filename.replace('.npz', '.npy')
    json_filename = filename.replace('.npz', '_meta.json')
    
    # Debug: Print array info
    print(f"  [DEBUG: h_current shape={h_current.shape}, dtype={h_current.dtype}, size={h_current.nbytes / (1024*1024):.2f} MB]")
    print(f"  [DEBUG: h_current is C-contiguous: {h_current.flags['C_CONTIGUOUS']}, writable: {h_current.flags['WRITEABLE']}]")
    print(f"  [DEBUG: Saving to {npy_filename}...]")
    
    # Save array as uncompressed binary (very fast)
    try:
        np.save(npy_filename, h_current)
        actual_size = os.path.getsize(npy_filename)
        print(f"  [DEBUG: np.save completed, file size on disk: {actual_size / (1024*1024):.2f} MB]")
    except Exception as e:
        print(f"  [ERROR during np.save: {e}]")
        raise
    
    # Save metadata as JSON
    metadata = {
        'grid_type': config.grid.grid_type,
        'lebedev_order': int(config.grid.lebedev_order),
        'n_layers': int(len(config.grid.layer_radii)),
        'mol1_name': config.molecules.mol1_name,
        'mol2_name': config.molecules.mol2_name,
        'shape': list(h_current.shape),
    }
    
    with open(json_filename, 'w') as f:
        json.dump(metadata, f)
    
    file_size_mb = os.path.getsize(npy_filename) / (1024 * 1024)
    print(f"  [Saved checkpoint: {npy_filename} ({file_size_mb:.2f} MB)]")


def load_lebedev_checkpoint(config, output_dir=None):
    """
    Load most recent checkpoint for layered Lebedev solver.
    
    Parameters
    ----------
    config : MOZConfig
        MOZ configuration for validation
    output_dir : str, optional
        Output directory (defaults to config.output.output_dir)
    
    Returns
    -------
    ndarray or None
        Loaded h array if successful, None otherwise
    """
    import os
    import glob
    import numpy as np
    import json
    
    if output_dir is None:
        output_dir = config.output.output_dir
    
    mol1_name = config.molecules.mol1_name
    mol2_name = config.molecules.mol2_name
    lebedev_order = config.grid.lebedev_order
    n_layers = len(config.grid.layer_radii)
    
    # Find all checkpoints matching this configuration (.npy files)
    pattern = f"checkpoint_{mol1_name}_{mol2_name}_lebedev{lebedev_order}_layers{n_layers}_iter*.npy"
    checkpoint_files = glob.glob(os.path.join(output_dir, pattern))
    
    if not checkpoint_files:
        return None
    
    # Load most recent checkpoint
    most_recent = max(checkpoint_files, key=os.path.getmtime)
    json_file = most_recent.replace('.npy', '_meta.json')
    
    try:
        # Load metadata for validation
        if os.path.exists(json_file):
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            
            # Validate configuration
            if metadata.get('grid_type') != config.grid.grid_type:
                print(f"  Checkpoint grid_type mismatch, ignoring")
                return None
            
            if metadata.get('lebedev_order') != config.grid.lebedev_order:
                print(f"  Checkpoint lebedev_order mismatch, ignoring")
                return None
            
            if metadata.get('n_layers') != len(config.grid.layer_radii):
                print(f"  Checkpoint n_layers mismatch, ignoring")
                return None
        
        # Load array (fast uncompressed read)
        h_init = np.load(most_recent)
        
        # Extract iteration from filename
        import re
        match = re.search(r'iter(\d+)', most_recent)
        iteration_str = f" (iteration {int(match.group(1))})" if match else ""
        
        file_size_mb = os.path.getsize(most_recent) / (1024 * 1024)
        print(f"✓ Loaded checkpoint from: {most_recent}")
        print(f"  File size: {file_size_mb:.2f} MB{iteration_str}")
        
        return h_init
        
    except Exception as exc:
        print(f"⚠ Error reading checkpoint {most_recent}: {exc}")
        return None


def save_layered_potential(filename, u_grid, coords, dV, euler_angles, config):
    """
    Save layered potential to HDF5 cache file.
    
    Parameters
    ----------
    filename : str
        Path to save potential cache file
    u_grid : ndarray
        Potential array
    coords : ndarray
        Grid coordinates (n_points, 3)
    dV : ndarray
        Volume elements (n_points,)
    euler_angles : ndarray
        Euler angles (n_orient, 3)
    config : MOZConfig
        MOZ configuration
    """
    import os
    import h5py
    
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    
    with h5py.File(filename, "w") as f:
        system = f.create_group("system")
        system.attrs["mol1_file"] = config.molecules.mol1_file
        system.attrs["mol2_file"] = config.molecules.mol2_file
        system.attrs["mol1_name"] = config.molecules.mol1_name
        system.attrs["mol2_name"] = config.molecules.mol2_name
        
        grid = f.create_group("grid")
        grid.create_dataset("coords", data=coords, compression="gzip", compression_opts=9)
        if np.ndim(dV) == 0:
            grid.create_dataset("dV", data=dV)
        else:
            grid.create_dataset("dV", data=dV, compression="gzip", compression_opts=9)
        grid.attrs["grid_type"] = config.grid.grid_type
        if config.grid.grid_type == "layered_cavity":
            grid.attrs["lebedev_order"] = config.grid.lebedev_order
            grid.attrs["layer_count"] = len(config.grid.layer_radii)
            # Store layer_radii as dataset (not attribute) to avoid size limits with many layers
            grid.create_dataset(
                "layer_radii",
                data=config.grid.layer_radii,
                compression="gzip",
                compression_opts=9,
            )
        elif config.grid.grid_type in {"cartesian", "fft_cartesian"}:
            grid.attrs["r_max"] = config.grid.r_max
            grid.attrs["n_points"] = config.grid.n_points
        elif config.grid.grid_type == "qc_grid":
            grid.attrs["r_max"] = config.grid.r_max
            grid.attrs["qc_n_radial"] = config.grid.qc_n_radial
            grid.attrs["qc_lebedev_degree"] = config.grid.qc_lebedev_degree
            grid.attrs["qc_r_min"] = config.grid.qc_r_min
            grid.attrs["qc_rtransform_m"] = config.grid.qc_rtransform_m
        
        rotation = f.create_group("rotation")
        rotation.create_dataset("euler_angles", data=euler_angles, compression="gzip", compression_opts=9)
        rotation.attrs["enabled"] = config.rotation.enabled
        rotation.attrs["n_orientations"] = config.rotation.n_orientations
        
        potential = f.create_group("potential")
        potential.create_dataset("u", data=u_grid, compression="gzip", compression_opts=9)
        potential.attrs["method"] = config.potential.method
        potential.attrs["interaction_type"] = config.potential.interaction_type
        potential.attrs["clip_min"] = config.potential.clip_min
        potential.attrs["clip_max"] = config.potential.clip_max
    
    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    print(f"✓ Saved potential cache to: {filename}")
    print(f"  File size: {file_size_mb:.2f} MB")
