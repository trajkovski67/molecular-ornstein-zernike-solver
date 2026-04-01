import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def reconstruct_h_omega(coeffs_h_r, D):
   """Rekonstruiere h(r, Ω) für ein fixes r: gibt Vektor über Orientierungen."""
   h_omega = D @ coeffs_h_r  # komplex
   # kleine imag-Anteile wegdrücken, falls Rauschen
   h_omega = np.real_if_close(h_omega, tol=1e-8)
   return h_omega.real  # nur Realteil

def orientation_average(h_grid, orientation_weights=None):
   """
   h_grid: shape (n_r, n_orient)
   orientation_weights: shape (n_orient,) oder None for uniform (equal weights)
   Returns: h_avg(r) = <h(r,Ω)>_Ω
   """
   if orientation_weights is None:
      return np.mean(h_grid, axis=1)
   w = np.asarray(orientation_weights)
   w = w / np.sum(w)
   return (h_grid * w[None, :]).sum(axis=1)

def plot_h_slices(r_grid, coeffs_h, D, orientation_idx=None, orientation_weights=None):
   """
   Plot:
   - h(r,Ω_fixed) if orientation_idx provided
   - orientation-averaged h(r)
   - g(r)=1+h(r) averaged
   """
   n_r = len(r_grid)
   n_orient = D.shape[0]

   # build full h(r,Ω) grid
   h_grid = np.zeros((n_r, n_orient))
   for i in range(n_r):
      h_grid[i] = reconstruct_h_omega(coeffs_h[i], D)

   # radial average
   h_avg = orientation_average(h_grid, orientation_weights)
   g_avg = 1.0 + h_avg

   fig, ax = plt.subplots(figsize=(6,4))
   ax.plot(r_grid, h_avg, label=r'$\langle h(r,\Omega)\rangle_\Omega$')
   ax.plot(r_grid, g_avg, label=r'$\langle g(r,\Omega)\rangle_\Omega = 1+h$')
   if orientation_idx is not None:
      if orientation_idx < 0 or orientation_idx >= n_orient:
         raise ValueError("orientation_idx out of range")
      h_slice = h_grid[:, orientation_idx]
      ax.plot(r_grid, h_slice, linestyle='--', label=f'h(r,Ω[{orientation_idx}])')
   ax.set_xlabel("r")
   ax.set_ylabel("correlation")
   ax.set_title("Totale Korrelationsfunktion")
   ax.legend()
   ax.grid(True)
   plt.tight_layout()
   plt.show()

def plot_h_heatmap(r_grid, coeffs_h, D, orientation_labels=None):
   """
   Heatmap von h(r,Ω) über r (y) und Orientierung-index (x) zur Diagnose.
   """
   n_r = len(r_grid)
   n_orient = D.shape[0]
   h_grid = np.zeros((n_r, n_orient))
   for i in range(n_r):
      h_grid[i] = reconstruct_h_omega(coeffs_h[i], D)

   fig, ax = plt.subplots(figsize=(8,5))
   im = ax.imshow(h_grid.T, aspect='auto', origin='lower',
                  extent=[r_grid[0], r_grid[-1], 0, n_orient])
   ax.set_xlabel("r")
   ax.set_ylabel("orientation index")
   ax.set_title("h(r, Ω) heatmap")
   cbar = fig.colorbar(im, ax=ax, label='h')
   plt.tight_layout()
   plt.show()


def plot_interactive_slice(data, x_axis, y_axis, z_axis, euler_angles=None, 
                           slice_axis='z', data_label='h(r)', vmin=None, vmax=None):
   """
   Interactive 2D slice plot with sliders for 3rd dimension and orientations.
   
   Parameters
   ----------
   data : ndarray
       Data array with shape (n_orient, Nx, Ny, Nz) or (Nx, Ny, Nz)
   x_axis : ndarray
       1D array of x-coordinates
   y_axis : ndarray
       1D array of y-coordinates
   z_axis : ndarray
       1D array of z-coordinates
   euler_angles : ndarray, optional
       Array of Euler angles with shape (n_orient, 3) [theta, phi, gamma]
       If None, assumes single orientation
   slice_axis : str
       Which axis to slice through: 'x', 'y', or 'z' (default: 'z')
   data_label : str
       Label for the data (used in title and colorbar)
   vmin, vmax : float, optional
       Color scale limits. If None, uses data min/max
   
   Returns
   -------
   fig : matplotlib.figure.Figure
       The figure object (call plt.show() to display)
   
   Examples
   --------
   >>> fig = plot_interactive_slice(h_sol, x, y, z, euler_angles, data_label='h(r)')
   >>> plt.show()
   """
   # Handle input dimensions
   if data.ndim == 3:
       # Single orientation: add orientation dimension
       data = data[np.newaxis, ...]
       has_orientations = False
   elif data.ndim == 4:
       has_orientations = True
   else:
       raise ValueError(f"data must be 3D or 4D, got shape {data.shape}")
   
   n_orient, Nx, Ny, Nz = data.shape
   
   # Set up orientation information
   if euler_angles is None:
       euler_angles = np.array([[0.0, 0.0, 0.0]])
       has_orientations = False
   
   # Validate euler_angles shape
   if euler_angles.shape[0] != n_orient:
       raise ValueError(f"euler_angles has {euler_angles.shape[0]} orientations, "
                       f"but data has {n_orient}")
   
   # Determine slice configuration
   if slice_axis.lower() == 'z':
       slice_dim = 2
       dim1_axis = x_axis
       dim2_axis = y_axis
       slice_label_axis = z_axis
       xlabel, ylabel = 'x (bohr)', 'y (bohr)'
       slice_label = 'z'
   elif slice_axis.lower() == 'y':
       slice_dim = 1
       dim1_axis = x_axis
       dim2_axis = z_axis
       slice_label_axis = y_axis
       xlabel, ylabel = 'x (bohr)', 'z (bohr)'
       slice_label = 'y'
   elif slice_axis.lower() == 'x':
       slice_dim = 0
       dim1_axis = y_axis
       dim2_axis = z_axis
       slice_label_axis = x_axis
       xlabel, ylabel = 'y (bohr)', 'z (bohr)'
       slice_label = 'x'
   else:
       raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got {slice_axis}")
   
   # Create figure with space for sliders
   fig = plt.figure(figsize=(10, 8))
   
   # Main plot axes
   ax = fig.add_axes([0.1, 0.35, 0.8, 0.55])
   
   # Initial slice indices
   initial_slice_idx = len(slice_label_axis) // 2
   initial_orient_idx = 0
   initial_theta_idx = 0
   initial_phi_idx = 0
   
   # Determine color scale
   if vmin is None:
       vmin = np.min(data)
   if vmax is None:
       vmax = np.max(data)
   
   # Extract initial slice
   if slice_dim == 0:
       initial_slice = data[initial_orient_idx, initial_slice_idx, :, :].T
   elif slice_dim == 1:
       initial_slice = data[initial_orient_idx, :, initial_slice_idx, :].T
   else:  # slice_dim == 2
       initial_slice = data[initial_orient_idx, :, :, initial_slice_idx].T
   
   # Create initial plot
   im = ax.imshow(initial_slice, extent=[dim1_axis[0], dim1_axis[-1], 
                                          dim2_axis[0], dim2_axis[-1]], 
                  origin='lower', cmap='RdBu_r', vmin=vmin, vmax=vmax)
   ax.set_xlabel(xlabel)
   ax.set_ylabel(ylabel)
   ax.axhline(0, color='k', linewidth=0.5, alpha=0.3)
   ax.axvline(0, color='k', linewidth=0.5, alpha=0.3)
   
   # Update title
   slice_val = slice_label_axis[initial_slice_idx]
   theta_val, phi_val, gamma_val = euler_angles[initial_orient_idx]
   title = (f'{data_label} - 2D Slice ({slice_label}={slice_val:.2f} bohr)\n'
           f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
           f'γ={np.degrees(gamma_val):.1f}°')
   ax.set_title(title)
   
   # Colorbar
   cbar = fig.colorbar(im, ax=ax, label=data_label)
   
   # Create sliders
   slider_height = 0.03
   slider_spacing = 0.05
   slider_left = 0.15
   slider_width = 0.7
   
   # Position slider (3rd dimension)
   ax_slice = fig.add_axes([slider_left, 0.25, slider_width, slider_height])
   slider_slice = Slider(ax_slice, f'{slice_label} index', 0, len(slice_label_axis)-1, 
                         valinit=initial_slice_idx, valstep=1)
   
   if has_orientations and n_orient > 1:
       # Orientation index slider
       ax_orient = fig.add_axes([slider_left, 0.18, slider_width, slider_height])
       slider_orient = Slider(ax_orient, 'Orientation', 0, n_orient-1, 
                             valinit=initial_orient_idx, valstep=1)
       
       # Theta slider (polar angle)
       unique_thetas = np.unique(euler_angles[:, 0])
       ax_theta = fig.add_axes([slider_left, 0.11, slider_width, slider_height])
       slider_theta = Slider(ax_theta, 'θ (polar)', 0, len(unique_thetas)-1, 
                            valinit=initial_theta_idx, valstep=1)
       
       # Phi slider (azimuthal angle)
       unique_phis = np.unique(euler_angles[:, 1])
       ax_phi = fig.add_axes([slider_left, 0.04, slider_width, slider_height])
       slider_phi = Slider(ax_phi, 'φ (azimuthal)', 0, len(unique_phis)-1, 
                          valinit=initial_phi_idx, valstep=1)
   else:
       slider_orient = None
       slider_theta = None
       slider_phi = None
       unique_thetas = None
       unique_phis = None
   
   # Flag to prevent recursive updates
   updating = [False]
   
   # Update function
   def update(val):
       if updating[0]:
           return
       
       updating[0] = True
       try:
           slice_idx = int(slider_slice.val)
           
           if slider_orient is not None:
               # Find orientation matching theta and phi sliders
               theta_idx = int(slider_theta.val)
               phi_idx = int(slider_phi.val)
               
               target_theta = unique_thetas[theta_idx]
               target_phi = unique_phis[phi_idx]
               
               # Find closest matching orientation
               orient_idx = 0
               min_dist = float('inf')
               for i in range(n_orient):
                   theta_i, phi_i, _ = euler_angles[i]
                   dist = (theta_i - target_theta)**2 + (phi_i - target_phi)**2
                   if dist < min_dist:
                       min_dist = dist
                       orient_idx = i
               
               # Update orientation slider to match
               if slider_orient.val != orient_idx:
                   slider_orient.set_val(orient_idx)
           else:
               orient_idx = 0
           
           # Extract new slice
           if slice_dim == 0:
               new_slice = data[orient_idx, slice_idx, :, :].T
           elif slice_dim == 1:
               new_slice = data[orient_idx, :, slice_idx, :].T
           else:  # slice_dim == 2
               new_slice = data[orient_idx, :, :, slice_idx].T
           
           # Update image
           im.set_data(new_slice)
           
           # Update title
           slice_val = slice_label_axis[slice_idx]
           theta_val, phi_val, gamma_val = euler_angles[orient_idx]
           title = (f'{data_label} - 2D Slice ({slice_label}={slice_val:.2f} bohr)\n'
                   f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
                   f'γ={np.degrees(gamma_val):.1f}°, orientation={orient_idx}')
           ax.set_title(title)
           
           fig.canvas.draw_idle()
       finally:
           updating[0] = False
   
   # Connect sliders
   slider_slice.on_changed(update)
   if slider_orient is not None:
       slider_orient.on_changed(update)
       slider_theta.on_changed(update)
       slider_phi.on_changed(update)
   
   return fig


def plot_interactive_slice_dual(data1, data2, x_axis, y_axis, z_axis, euler_angles=None,
                                slice_axis='z', data_labels=None, vmin=None, vmax=None):
   """
   Interactive dual 2D slice plot with sliders - shows two datasets side by side.
   
   Parameters
   ----------
   data1, data2 : ndarray
       Data arrays with shape (n_orient, Nx, Ny, Nz) or (Nx, Ny, Nz)
   x_axis : ndarray
       1D array of x-coordinates
   y_axis : ndarray
       1D array of y-coordinates
   z_axis : ndarray
       1D array of z-coordinates
   euler_angles : ndarray, optional
       Array of Euler angles with shape (n_orient, 3) [theta, phi, gamma]
   slice_axis : str
       Which axis to slice through: 'x', 'y', or 'z' (default: 'z')
   data_labels : list of str
       Labels for the two datasets [label1, label2]
   vmin, vmax : float, optional
       Color scale limits (applied to both plots)
   
   Returns
   -------
   fig : matplotlib.figure.Figure
       The figure object (call plt.show() to display)
   """
   # Handle input dimensions
   if data1.ndim == 3:
       data1 = data1[np.newaxis, ...]
       has_orientations = False
   elif data1.ndim == 4:
       has_orientations = True
   else:
       raise ValueError(f"data1 must be 3D or 4D, got shape {data1.shape}")
   
   if data2.ndim == 3:
       data2 = data2[np.newaxis, ...]
   elif data2.ndim != 4:
       raise ValueError(f"data2 must be 3D or 4D, got shape {data2.shape}")
   
   if data1.shape != data2.shape:
       raise ValueError(f"data1 and data2 must have same shape, got {data1.shape} and {data2.shape}")
   
   n_orient, Nx, Ny, Nz = data1.shape
   
   # Set up orientation information
   if euler_angles is None:
       euler_angles = np.array([[0.0, 0.0, 0.0]])
       has_orientations = False
   
   if euler_angles.shape[0] != n_orient:
       raise ValueError(f"euler_angles has {euler_angles.shape[0]} orientations, "
                       f"but data has {n_orient}")
   
   # Default labels
   if data_labels is None:
       data_labels = ['Data 1', 'Data 2']
   
   # Determine slice configuration
   if slice_axis.lower() == 'z':
       slice_dim = 2
       dim1_axis = x_axis
       dim2_axis = y_axis
       slice_label_axis = z_axis
       xlabel, ylabel = 'x (bohr)', 'y (bohr)'
       slice_label = 'z'
   elif slice_axis.lower() == 'y':
       slice_dim = 1
       dim1_axis = x_axis
       dim2_axis = z_axis
       slice_label_axis = y_axis
       xlabel, ylabel = 'x (bohr)', 'z (bohr)'
       slice_label = 'y'
   elif slice_axis.lower() == 'x':
       slice_dim = 0
       dim1_axis = y_axis
       dim2_axis = z_axis
       slice_label_axis = x_axis
       xlabel, ylabel = 'y (bohr)', 'z (bohr)'
       slice_label = 'x'
   else:
       raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got {slice_axis}")
   
   # Create figure with two subplots side by side
   fig = plt.figure(figsize=(16, 7))
   
   # Two plot axes side by side
   ax1 = fig.add_axes([0.05, 0.35, 0.38, 0.55])
   ax2 = fig.add_axes([0.52, 0.35, 0.38, 0.55])
   
   # Initial slice indices
   initial_slice_idx = len(slice_label_axis) // 2
   initial_orient_idx = 0
   initial_theta_idx = 0
   initial_phi_idx = 0
   
   # Determine color scale
   if vmin is None:
       vmin = min(np.min(data1), np.min(data2))
   if vmax is None:
       vmax = max(np.max(data1), np.max(data2))
   
   # Extract initial slices
   if slice_dim == 0:
       initial_slice1 = data1[initial_orient_idx, initial_slice_idx, :, :].T
       initial_slice2 = data2[initial_orient_idx, initial_slice_idx, :, :].T
   elif slice_dim == 1:
       initial_slice1 = data1[initial_orient_idx, :, initial_slice_idx, :].T
       initial_slice2 = data2[initial_orient_idx, :, initial_slice_idx, :].T
   else:  # slice_dim == 2
       initial_slice1 = data1[initial_orient_idx, :, :, initial_slice_idx].T
       initial_slice2 = data2[initial_orient_idx, :, :, initial_slice_idx].T
   
   # Create initial plots
   extent = [dim1_axis[0], dim1_axis[-1], dim2_axis[0], dim2_axis[-1]]
   
   im1 = ax1.imshow(initial_slice1, extent=extent, origin='lower', 
                    cmap='RdBu_r', vmin=vmin, vmax=vmax)
   ax1.set_xlabel(xlabel)
   ax1.set_ylabel(ylabel)
   ax1.axhline(0, color='k', linewidth=0.5, alpha=0.3)
   ax1.axvline(0, color='k', linewidth=0.5, alpha=0.3)
   
   im2 = ax2.imshow(initial_slice2, extent=extent, origin='lower',
                    cmap='RdBu_r', vmin=vmin, vmax=vmax)
   ax2.set_xlabel(xlabel)
   ax2.set_ylabel(ylabel)
   ax2.axhline(0, color='k', linewidth=0.5, alpha=0.3)
   ax2.axvline(0, color='k', linewidth=0.5, alpha=0.3)
   
   # Update titles
   slice_val = slice_label_axis[initial_slice_idx]
   theta_val, phi_val, gamma_val = euler_angles[initial_orient_idx]
   subtitle = (f'{slice_label}={slice_val:.2f} bohr, '
              f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
              f'γ={np.degrees(gamma_val):.1f}°, orient={initial_orient_idx}')
   
   ax1.set_title(f'{data_labels[0]}\n{subtitle}')
   ax2.set_title(f'{data_labels[1]}\n{subtitle}')
   
   # Shared colorbar
   cbar_ax = fig.add_axes([0.92, 0.35, 0.02, 0.55])
   fig.colorbar(im1, cax=cbar_ax, label='Value')
   
   # Create sliders
   slider_height = 0.03
   slider_left = 0.15
   slider_width = 0.7
   
   # Position slider
   ax_slice = fig.add_axes([slider_left, 0.25, slider_width, slider_height])
   slider_slice = Slider(ax_slice, f'{slice_label} index', 0, len(slice_label_axis)-1,
                         valinit=initial_slice_idx, valstep=1)
   
   if has_orientations and n_orient > 1:
       # Orientation index slider
       ax_orient = fig.add_axes([slider_left, 0.18, slider_width, slider_height])
       slider_orient = Slider(ax_orient, 'Orientation', 0, n_orient-1,
                             valinit=initial_orient_idx, valstep=1)
       
       # Theta slider
       unique_thetas = np.unique(euler_angles[:, 0])
       ax_theta = fig.add_axes([slider_left, 0.11, slider_width, slider_height])
       slider_theta = Slider(ax_theta, 'θ (polar)', 0, len(unique_thetas)-1,
                            valinit=initial_theta_idx, valstep=1)
       
       # Phi slider
       unique_phis = np.unique(euler_angles[:, 1])
       ax_phi = fig.add_axes([slider_left, 0.04, slider_width, slider_height])
       slider_phi = Slider(ax_phi, 'φ (azimuthal)', 0, len(unique_phis)-1,
                          valinit=initial_phi_idx, valstep=1)
   else:
       slider_orient = None
       slider_theta = None
       slider_phi = None
       unique_thetas = None
       unique_phis = None
   
   # Flag to prevent recursive updates
   updating = [False]
   
   # Update function
   def update(val):
       if updating[0]:
           return
       
       updating[0] = True
       try:
           slice_idx = int(slider_slice.val)
           
           if slider_orient is not None:
               # Find orientation matching theta and phi sliders
               theta_idx = int(slider_theta.val)
               phi_idx = int(slider_phi.val)
               
               target_theta = unique_thetas[theta_idx]
               target_phi = unique_phis[phi_idx]
               
               # Find closest matching orientation
               orient_idx = 0
               min_dist = float('inf')
               for i in range(n_orient):
                   theta_i, phi_i, _ = euler_angles[i]
                   dist = (theta_i - target_theta)**2 + (phi_i - target_phi)**2
                   if dist < min_dist:
                       min_dist = dist
                       orient_idx = i
               
               if slider_orient.val != orient_idx:
                   slider_orient.set_val(orient_idx)
           else:
               orient_idx = 0
           
           # Extract new slices
           if slice_dim == 0:
               new_slice1 = data1[orient_idx, slice_idx, :, :].T
               new_slice2 = data2[orient_idx, slice_idx, :, :].T
           elif slice_dim == 1:
               new_slice1 = data1[orient_idx, :, slice_idx, :].T
               new_slice2 = data2[orient_idx, :, slice_idx, :].T
           else:  # slice_dim == 2
               new_slice1 = data1[orient_idx, :, :, slice_idx].T
               new_slice2 = data2[orient_idx, :, :, slice_idx].T
           
           # Update images
           im1.set_data(new_slice1)
           im2.set_data(new_slice2)
           
           # Update titles
           slice_val = slice_label_axis[slice_idx]
           theta_val, phi_val, gamma_val = euler_angles[orient_idx]
           subtitle = (f'{slice_label}={slice_val:.2f} bohr, '
                      f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
                      f'γ={np.degrees(gamma_val):.1f}°, orient={orient_idx}')
           
           ax1.set_title(f'{data_labels[0]}\n{subtitle}')
           ax2.set_title(f'{data_labels[1]}\n{subtitle}')
           
           fig.canvas.draw_idle()
       finally:
           updating[0] = False
   
   # Connect sliders
   slider_slice.on_changed(update)
   if slider_orient is not None:
       slider_orient.on_changed(update)
       slider_theta.on_changed(update)
       slider_phi.on_changed(update)
   
   return fig


def plot_interactive_slice_quad(data1, data2, data3, data4, x_axis, y_axis, z_axis, 
                                euler_angles=None, slice_axis='z', data_labels=None,
                                vmins=None, vmaxs=None):
   """
   Interactive quad 2D slice plot with sliders - shows four datasets in 2x2 grid.
   
   Parameters
   ----------
   data1, data2, data3, data4 : ndarray
       Data arrays with shape (n_orient, Nx, Ny, Nz) or (Nx, Ny, Nz)
   x_axis, y_axis, z_axis : ndarray
       1D arrays of coordinates
   euler_angles : ndarray, optional
       Array of Euler angles with shape (n_orient, 3)
   slice_axis : str
       Which axis to slice through: 'x', 'y', or 'z' (default: 'z')
   data_labels : list of str
       Labels for the four datasets
   vmins, vmaxs : list of float, optional
       Color scale limits for each plot. None means auto-scale for that plot.
   
   Returns
   -------
   fig : matplotlib.figure.Figure
   """
   # Handle input dimensions
   datasets = [data1, data2, data3, data4]
   for i, data in enumerate(datasets):
       if data.ndim == 3:
           datasets[i] = data[np.newaxis, ...]
       elif data.ndim != 4:
           raise ValueError(f"data{i+1} must be 3D or 4D, got shape {data.shape}")
   
   data1, data2, data3, data4 = datasets
   has_orientations = (data1.shape[0] > 1)
   
   # Check all have same shape
   shape = data1.shape
   for i, data in enumerate([data2, data3, data4], start=2):
       if data.shape != shape:
           raise ValueError(f"All data must have same shape, data{i} differs")
   
   n_orient, Nx, Ny, Nz = shape
   
   # Set up orientation information
   if euler_angles is None:
       euler_angles = np.array([[0.0, 0.0, 0.0]])
       has_orientations = False
   
   if euler_angles.shape[0] != n_orient:
       raise ValueError(f"euler_angles has {euler_angles.shape[0]} orientations, "
                       f"but data has {n_orient}")
   
   # Default labels
   if data_labels is None:
       data_labels = ['Data 1', 'Data 2', 'Data 3', 'Data 4']
   
   # Default color limits
   if vmins is None:
       vmins = [None, None, None, None]
   if vmaxs is None:
       vmaxs = [None, None, None, None]
   
   # Auto-scale if needed
   for i in range(4):
       if vmins[i] is None:
           vmins[i] = np.min(datasets[i])
       if vmaxs[i] is None:
           vmaxs[i] = np.max(datasets[i])
   
   # Determine slice configuration
   if slice_axis.lower() == 'z':
       slice_dim = 2
       dim1_axis = x_axis
       dim2_axis = y_axis
       slice_label_axis = z_axis
       xlabel, ylabel = 'x (bohr)', 'y (bohr)'
       slice_label = 'z'
   elif slice_axis.lower() == 'y':
       slice_dim = 1
       dim1_axis = x_axis
       dim2_axis = z_axis
       slice_label_axis = y_axis
       xlabel, ylabel = 'x (bohr)', 'z (bohr)'
       slice_label = 'y'
   elif slice_axis.lower() == 'x':
       slice_dim = 0
       dim1_axis = y_axis
       dim2_axis = z_axis
       slice_label_axis = x_axis
       xlabel, ylabel = 'y (bohr)', 'z (bohr)'
       slice_label = 'x'
   else:
       raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got {slice_axis}")
   
   # Create figure with 2x2 grid
   fig = plt.figure(figsize=(16, 14))
   
   # Create 4 subplots in 2x2 grid
   # Top row: data1 (left), data2 (right)
   # Bottom row: data3 (left), data4 (right)
   ax1 = fig.add_axes([0.05, 0.525, 0.38, 0.38])
   ax2 = fig.add_axes([0.52, 0.525, 0.38, 0.38])
   ax3 = fig.add_axes([0.05, 0.10, 0.38, 0.38])
   ax4 = fig.add_axes([0.52, 0.10, 0.38, 0.38])
   axes = [ax1, ax2, ax3, ax4]
   
   # Initial indices
   initial_slice_idx = len(slice_label_axis) // 2
   initial_orient_idx = 0
   initial_theta_idx = 0
   initial_phi_idx = 0
   
   # Extract initial slices
   extent = [dim1_axis[0], dim1_axis[-1], dim2_axis[0], dim2_axis[-1]]
   initial_slices = []
   ims = []
   
   for i, (data, ax, vmin, vmax, label) in enumerate(zip(datasets, axes, vmins, vmaxs, data_labels)):
       if slice_dim == 0:
           slice_data = data[initial_orient_idx, initial_slice_idx, :, :].T
       elif slice_dim == 1:
           slice_data = data[initial_orient_idx, :, initial_slice_idx, :].T
       else:  # slice_dim == 2
           slice_data = data[initial_orient_idx, :, :, initial_slice_idx].T
       
       initial_slices.append(slice_data)
       
       im = ax.imshow(slice_data, extent=extent, origin='lower',
                     cmap='RdBu_r', vmin=vmin, vmax=vmax)
       ax.set_xlabel(xlabel)
       ax.set_ylabel(ylabel)
       ax.axhline(0, color='k', linewidth=0.5, alpha=0.3)
       ax.axvline(0, color='k', linewidth=0.5, alpha=0.3)
       
       # Individual colorbar for each plot
       cbar_ax = fig.add_axes([0.05 + (i % 2) * 0.47 + 0.38, 
                               0.525 - (i // 2) * 0.425, 0.02, 0.38])
       fig.colorbar(im, cax=cbar_ax, label=label)
       
       ims.append(im)
   
   # Update titles
   slice_val = slice_label_axis[initial_slice_idx]
   theta_val, phi_val, gamma_val = euler_angles[initial_orient_idx]
   subtitle = (f'{slice_label}={slice_val:.2f} bohr, '
              f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
              f'γ={np.degrees(gamma_val):.1f}°, orient={initial_orient_idx}')
   
   for ax, label in zip(axes, data_labels):
       ax.set_title(f'{label}\n{subtitle}', fontsize=10)
   
   # Create sliders at the bottom
   slider_height = 0.02
   slider_left = 0.15
   slider_width = 0.7
   slider_bottom = 0.04
   
   # Position slider
   ax_slice = fig.add_axes([slider_left, slider_bottom, slider_width, slider_height])
   slider_slice = Slider(ax_slice, f'{slice_label} index', 0, len(slice_label_axis)-1,
                         valinit=initial_slice_idx, valstep=1)
   
   if has_orientations and n_orient > 1:
       # Orientation sliders
       ax_orient = fig.add_axes([slider_left, slider_bottom - 0.03, slider_width, slider_height])
       slider_orient = Slider(ax_orient, 'Orientation', 0, n_orient-1,
                             valinit=initial_orient_idx, valstep=1)
       
       unique_thetas = np.unique(euler_angles[:, 0])
       ax_theta = fig.add_axes([slider_left, slider_bottom - 0.06, slider_width, slider_height])
       slider_theta = Slider(ax_theta, 'θ (polar)', 0, len(unique_thetas)-1,
                            valinit=initial_theta_idx, valstep=1)
       
       unique_phis = np.unique(euler_angles[:, 1])
       ax_phi = fig.add_axes([slider_left, slider_bottom - 0.09, slider_width, slider_height])
       slider_phi = Slider(ax_phi, 'φ (azimuthal)', 0, len(unique_phis)-1,
                          valinit=initial_phi_idx, valstep=1)
   else:
       slider_orient = None
       slider_theta = None
       slider_phi = None
       unique_thetas = None
       unique_phis = None
   
   # Flag to prevent recursive updates
   updating = [False]
   
   # Update function
   def update(val):
       if updating[0]:
           return
       
       updating[0] = True
       try:
           slice_idx = int(slider_slice.val)
           
           if slider_orient is not None:
               theta_idx = int(slider_theta.val)
               phi_idx = int(slider_phi.val)
               
               target_theta = unique_thetas[theta_idx]
               target_phi = unique_phis[phi_idx]
               
               orient_idx = 0
               min_dist = float('inf')
               for i in range(n_orient):
                   theta_i, phi_i, _ = euler_angles[i]
                   dist = (theta_i - target_theta)**2 + (phi_i - target_phi)**2
                   if dist < min_dist:
                       min_dist = dist
                       orient_idx = i
               
               if slider_orient.val != orient_idx:
                   slider_orient.set_val(orient_idx)
           else:
               orient_idx = 0
           
           # Extract new slices for all datasets
           for i, (data, im) in enumerate(zip(datasets, ims)):
               if slice_dim == 0:
                   new_slice = data[orient_idx, slice_idx, :, :].T
               elif slice_dim == 1:
                   new_slice = data[orient_idx, :, slice_idx, :].T
               else:  # slice_dim == 2
                   new_slice = data[orient_idx, :, :, slice_idx].T
               
               im.set_data(new_slice)
           
           # Update titles
           slice_val = slice_label_axis[slice_idx]
           theta_val, phi_val, gamma_val = euler_angles[orient_idx]
           subtitle = (f'{slice_label}={slice_val:.2f} bohr, '
                      f'θ={np.degrees(theta_val):.1f}°, φ={np.degrees(phi_val):.1f}°, '
                      f'γ={np.degrees(gamma_val):.1f}°, orient={orient_idx}')
           
           for ax, label in zip(axes, data_labels):
               ax.set_title(f'{label}\n{subtitle}', fontsize=10)
           
           fig.canvas.draw_idle()
       finally:
           updating[0] = False
   
   # Connect sliders
   slider_slice.on_changed(update)
   if slider_orient is not None:
       slider_orient.on_changed(update)
       slider_theta.on_changed(update)
       slider_phi.on_changed(update)
   
   return fig
