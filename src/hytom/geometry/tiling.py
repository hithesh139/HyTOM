import os
import time
import numpy as np
import meshio
import matplotlib.pyplot as plt
from typing import Optional, Callable

from .mesh import LatticeMesher
from ..utils.optional import require_pyvista

def derive_mapping_function(data_path: str, normalization: float = 20.0) -> Callable[[float], float]:
    """
    Derives a polynomial mapping function (VF -> Thickness) from training data.
    
    Args:
        data_path: Path to the .npz file containing 'vf' and 't' data.
        normalization: Value to normalize the thickness data (pixels) to relative units.
    
    Returns:
        callable: A function f(rho) that returns relative thickness.
    """
    if not os.path.exists(data_path):
        print(f"[Tiling] No calibration data at {data_path}; using the default sqrt VF -> thickness mapping. "
              "Set calibration_path to a training_data.npz with 'vf' and 't' for a calibrated mapping.")
        return lambda rho: 0.5 * np.sqrt(np.clip(rho, 0, 1))
    print(f"Loading calibration data from {data_path}...")
    try:
        data = np.load(data_path)
        keys = list(data.keys())
        
        vf_key = 'vfs' if 'vfs' in keys else ('vf' if 'vf' in keys else None)
        t_key = 'thicknesses' if 'thicknesses' in keys else ('t' if 't' in keys else None)
        
        if vf_key is None or t_key is None:
            raise KeyError(f"Could not find VF or thickness keys in {keys}")
            
        vf = data[vf_key].flatten()
        t_raw = data[t_key].flatten()
    except Exception as e:
        print(f"Error loading calibration data: {e}. Falling back to default sqrt mapping.")
        return lambda rho: 0.5 * np.sqrt(np.clip(rho, 0, 1))

    # Normalize thickness
    t_rel = t_raw / normalization
    
    # Sort for plotting/fitting
    sort_idx = np.argsort(vf)
    vf_sorted = vf[sort_idx]
    t_sorted = t_rel[sort_idx]
    
    # Fit polynomial (Degree 4)
    coeffs = np.polyfit(vf_sorted, t_sorted, 4)
    poly = np.poly1d(coeffs)
    
    # Plot and save diagnostic
    try:
        plt.figure(figsize=(10, 6))
        plt.scatter(t_sorted, vf_sorted, alpha=0.1, s=1, label='Data (t/20.0)')
        
        vf_plot = np.linspace(0, 1, 100)
        t_plot = poly(vf_plot)
        plt.plot(t_plot, vf_plot, 'r-', linewidth=2, label='Poly Fit (deg=4)')
        
        plt.xlabel('Relative Thickness')
        plt.ylabel('Volume Fraction')
        plt.title(f'Thickness Mapping Calibration')
        plt.legend()
        plt.grid(True)
        plt.savefig('vf_thickness_fit_diagnostic.png')
        plt.close()
    except Exception:
        pass

    def mapping_func(rho: float) -> float:
        rho = np.clip(rho, 0.0, 1.0)
        t_val = poly(rho)
        return np.clip(t_val, 0.01, 1.0)

    return mapping_func

def generate_graded_structure(
    rho_grid: Optional[np.ndarray] = None, 
    pitch: float = 20.0, 
    output_file: str = "lattice.ply", 
    resolution: int = 20, 
    lattice_type: str = "bcc", 
    min_rho: float = 0.1, 
    smooth: bool = False, 
    calibration_path: Optional[str] = None,
    densities: Optional[np.ndarray] = None,
    positions: Optional[np.ndarray] = None
):
    """
    Generates a high-resolution graded lattice mesh from a density field.
    
    Args:
        rho_grid: 3D array of volume fractions (optional, legacy grid mode).
        pitch: Physical size of a unit cell [mm].
        output_file: Destination path.
        resolution: Voxels per unit cell dimension.
        lattice_type: Topology name (e.g. 'bcc', 'fcc').
        min_rho: Density threshold for element removal.
        smooth: If True, applies Taubin smoothing (exports to .ply).
        calibration_path: Path to training data for VF -> Thickness mapping.
        densities: Flat array of volume fractions (use with positions).
        positions: Flat array of centroids (N, 3) (use with densities).
    """
    if calibration_path is None:
        # Fallback to a default location if not provided
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        calibration_path = os.path.join(base_dir, "TPU70A_1", "bcc_25", "neural_surrogate_model", "training_data.npz")
    
    map_func = derive_mapping_function(calibration_path, normalization=20.0)

    print(f"\n[Tiling] Generating Graded Structure...")
    
    # 1. Setup Mesher
    from .mesh import LatticeMesher
    mesher = LatticeMesher(domain_size=1.0) 
    
    all_points = []
    all_cells = []
    cell_offset = 0
    
    # 2. Pre-compute Binned Templates
    n_bins = 20
    print(f"[Tiling] Pre-computing {n_bins} templates...")
    templates = {}
    for b in range(1, n_bins + 1):
        rho_val = b / n_bins
        t_val = map_func(rho_val)
        pts, hex_cells = mesher.generate_voxel_mesh(1, 1, 1, resolution, lattice_type, t_val)
        templates[b] = (pts, hex_cells)
        
    # 3. Assembly
    print("[Tiling] Assembling global mesh...")
    t0 = time.time()
    count = 0
    
    if positions is not None and densities is not None:
        # Position-based (Centroid) Mode
        for i in range(len(densities)):
            rho = densities[i]
            if rho < min_rho: continue
            
            bin_idx = int(np.ceil(rho * n_bins))
            bin_idx = max(1, min(bin_idx, n_bins))
            
            pts_local, hex_cells_local = templates[bin_idx]
            
            # Center the template (0-1) around 0.5 before offset
            # LatticeMesher generates in [0, 1]. Centroid of cell is [0.5, 0.5, 0.5].
            # Global Position = Centroid + (Local - 0.5) * pitch
            offset = positions[i] # This is already the centroid
            pts_global = ((pts_local - 0.5) * pitch) + offset
            
            all_points.append(pts_global)
            all_cells.append(hex_cells_local + cell_offset)
            
            cell_offset += len(pts_local)
            count += 1
    elif rho_grid is not None:
        # Legacy Grid Mode
        nx, ny, nz = rho_grid.shape
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    rho = rho_grid[x,y,z]
                    if rho < min_rho: continue
                    
                    bin_idx = int(np.ceil(rho * n_bins))
                    bin_idx = max(1, min(bin_idx, n_bins))
                    
                    pts_local, hex_cells_local = templates[bin_idx]
                    
                    # In grid mode, (x,y,z) * pitch is the MIN corner
                    offset = np.array([x, y, z], dtype=float) * pitch
                    pts_global = (pts_local * pitch) + offset
                    
                    all_points.append(pts_global)
                    all_cells.append(hex_cells_local + cell_offset)
                    
                    cell_offset += len(pts_local)
                    count += 1
    else:
        print("[Error] Either (positions, densities) or rho_grid must be provided.")
        return

    if count == 0:
        print("[Warning] No active cells generated.")
        return

    total_points = np.concatenate(all_points, axis=0)
    total_cells = np.concatenate(all_cells, axis=0)
    
    # 4. Global Node Merging (Connect Neighbors)
    print(f"[Tiling] Connecting neighboring lattices (Global Node Merge for {count} cells)...")
    # Rounding to 1/1000th of pitch to avoid floating point gaps
    tol = pitch * 1e-4
    rounded_points = np.round(total_points / tol) * tol
    unique_points, inverse_mapping = np.unique(rounded_points, axis=0, return_inverse=True)
    
    # Update cell indices to use unique nodes
    total_cells = inverse_mapping[total_cells]
    total_points = unique_points
    
    print(f"[Tiling] Merged point cloud from {cell_offset} to {len(total_points)} unique nodes.")
    
    # 5. Export Raw connected Mesh (.vtu)
    vtu_out = os.path.splitext(output_file)[0] + "_raw.vtu"
    mesh = meshio.Mesh(points=total_points, cells=[("hexahedron", total_cells)])
    mesh.write(vtu_out)
    print(f"[Tiling] Merged raw voxel mesh saved to {vtu_out}")
    
    # 6. Export Smoothed Surface (.ply)
    if smooth:
        print("[Tiling] Smoothing and Surface Extraction...")
        cell_types = np.full(len(total_cells), 12, dtype=np.uint8) 
        cells_with_count = np.hstack([np.full((len(total_cells), 1), 8), total_cells])
        cells_flat = cells_with_count.flatten()
        
        pv = require_pyvista("smoothed surface export (smooth=True)")
        grid = pv.UnstructuredGrid(cells_flat, cell_types, total_points)
        surf = grid.extract_surface(algorithm='dataset_surface')
        smoothed = surf.smooth_taubin(n_iter=50, pass_band=0.05, non_manifold_smoothing=True, normalize_coordinates=True)
        
        ply_out = os.path.splitext(output_file)[0] + "_smooth.ply"
        smoothed.save(ply_out)
        print(f"[Tiling] Surface mesh saved to {ply_out}")
            
    print(f"[Tiling] Assembly completed in {time.time()-t0:.2f}s.")
