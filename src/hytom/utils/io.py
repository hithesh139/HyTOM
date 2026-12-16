import os
import meshio
import numpy as np
import jax.numpy as jnp
from typing import Optional

from .optional import require_pyvista

class IOUtils:
    """
    Provides utilities for exporting 3D geometries and physical fields.
    """
    
    @staticmethod
    def save_vtu(fname: str, 
                 nodes: np.ndarray, 
                 conn: np.ndarray, 
                 u: jnp.ndarray, 
                 rho: jnp.ndarray,
                 solver, 
                 f_ext: Optional[jnp.ndarray] = None,
                 state: Optional[dict] = None,
                 save_enabled: bool = True):
        if not save_enabled:
            return
            
        nodes_3d = np.array(nodes)
        if nodes_3d.shape[1] == 2:
            nodes_3d = np.hstack([nodes_3d, np.zeros((nodes_3d.shape[0], 1))])
            
        u_3d = np.array(u).reshape(-1, 3)
        cells = [("hexahedron", np.array(conn))]
        point_data = {"Displacement": u_3d}
        
        # Compute stresses and strains (if not provided)
        if state is None:
            state = solver.compute_full_state(rho, u, f_ext=f_ext)
            
        if "reaction_vector" in state:
            point_data["ReactionForce"] = np.array(state["reaction_vector"])
        
        cell_data = {
            "rho": [np.array(rho)],
            "StrainEnergy": [np.array(state["psi"])],
            "VonMises": [np.array(state["von_mises"])],
            "TotalStress": [np.array(state["stress"]).reshape(-1, 9)],
            "MaterialStress": [np.array(state["mat_stress"]).reshape(-1, 9)],
            "GreenLagrangeStrain": [np.array(state["green_lagrange"]).reshape(-1, 9)]
        }
        
        mesh = meshio.Mesh(points=nodes_3d, cells=cells, point_data=point_data, cell_data=cell_data)
        mesh.write(fname)

    @staticmethod
    def write_pvd(out_dir: str, name: str, files: list, times: list, save_enabled: bool = True):
        if not save_enabled:
            return
            
        pvd_path = os.path.join(out_dir, f"{name}.pvd")
        with open(pvd_path, "w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
            f.write('  <Collection>\n')
            for t, file_path in zip(times, files):
                rel_path = os.path.basename(file_path)
                f.write(f'    <DataSet timestep="{t}" group="" part="0" file="{rel_path}"/>\n')
            f.write('  </Collection>\n')
            f.write('</VTKFile>\n')

    @staticmethod
    def generate_filename(lattice_type: str, thickness: float, domain_size: float, nx: int, ny: int, nz: int, res: int, suffix: str, extension: str) -> str:
        """Generates standard filename string."""
        unit_cell_phys_size = domain_size / nx
        phys_thickness = thickness * unit_cell_phys_size
        
        if not extension.startswith('.'): extension = '.' + extension

        cells_str = f"{nx}x{ny}x{nz}"
        filename = (
            f"{lattice_type}_"
            f"{phys_thickness:.3f}_"
            f"{domain_size}_"
            f"{cells_str}_"
            f"{res}_"
            f"{suffix}"
            f"{extension}"
        )
        return filename

    @staticmethod
    def save_voxel_mesh(points: np.ndarray, cells: np.ndarray, filename: str, output_dir: str) -> None:
        """Saves raw voxel mesh."""
        if points is None: return
        
        cells_dict = [("hexahedron", cells)]
        mesh = meshio.Mesh(points=points, cells=cells_dict)
        
        os.makedirs(output_dir, exist_ok=True)
        full_path = os.path.join(output_dir, filename)
        try:
            mesh.write(full_path)
            print(f"[Export] Saved raw voxel mesh to {full_path}")
        except Exception as e:
            print(f"[Export] Error saving file: {e}")

    @staticmethod
    def save_smoothed_surface(points: np.ndarray, cells: np.ndarray, filename: str, output_dir: str, n_iter: int = 100, pass_band: float = 0.1) -> None:
        """Saves smoothed surface mesh."""
        if points is None: return

        pv = require_pyvista("save_smoothed_surface")
        tmp_meshio = meshio.Mesh(points=points, cells=[("hexahedron", cells)])
        pv_raw = pv.from_meshio(tmp_meshio)
        raw_surf = pv_raw.extract_surface(algorithm='dataset_surface')

        smoothed = raw_surf.smooth_taubin(
            n_iter=n_iter,
            pass_band=pass_band,
            non_manifold_smoothing=True,
            normalize_coordinates=True
        )
        
        os.makedirs(output_dir, exist_ok=True)
        full_path = os.path.join(output_dir, filename)
        smoothed.save(full_path)
        print(f"[Export] Smoothed mesh saved to {full_path}")

    @staticmethod
    def save_graph_data(nodes: np.ndarray, edges: np.ndarray, radii: np.ndarray, lattice_type: str, filename: str, output_dir: str) -> None:
        """Saves graph data to NPZ."""
        if nodes is None: return
        
        os.makedirs(output_dir, exist_ok=True)
        full_path = os.path.join(output_dir, filename)
        
        np.savez(full_path, 
                 nodes=nodes, 
                 connectivity=edges, 
                 radii=radii,
                 lattice_type=lattice_type)
        print(f"[Export] Graph data saved to {full_path}")

    @staticmethod
    def save_checkpoint(out_dir: str, data: dict):
        """Saves optimization state to checkpoint.npz."""
        path = os.path.join(out_dir, "checkpoint.npz")
        # Convert all JAX arrays to numpy for persistence
        save_data = {k: np.array(v) for k, v in data.items()}
        np.savez(path, **save_data)
        
    @staticmethod
    def load_checkpoint(out_dir: str) -> dict:
        """Loads optimization state from checkpoint.npz if it exists."""
        path = os.path.join(out_dir, "checkpoint.npz")
        if not os.path.exists(path):
            return None
        with np.load(path, allow_pickle=True) as data:
            return {k: jnp.array(v) for k, v in data.items()}
