
import numpy as np
from .lattice import get_lattice_struts
from .mesh import LatticeMesher
import meshio

from ..utils.optional import require_pyvista

class LatticeGraphGenerator:
    def __init__(self, domain_size=1.0):
        self.domain_size = domain_size
        self.graph_nodes = None
        self.graph_edges = None
        self.smooth_volume = 0.0
        self.strut_radius = 0.0

    def generate_graph(self, nx: int, ny: int, nz: int, lattice_type: str, thickness: float, res: int = 100, compute_volume: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates the graph representation (nodes and edges) of the lattice.
        
        Args:
            nx: Number of unit cells in X.
            ny: Number of unit cells in Y.
            nz: Number of unit cells in Z.
            lattice_type: Lattice topology.
            thickness: Strut thickness (sets the radius).
            res: Resolution for volume calculation.
            compute_volume: Whether to compute the smooth volume of the lattice (computationally heavy).
            
        Returns:
            nodes: (N, 3) array of coordinates.
            edges: (M, 2) array of node indices.
        """
        # 1. Calculate dimensions
        unit_cell_size = np.array([
            self.domain_size / nx,
            self.domain_size / ny,
            self.domain_size / nz
        ])
        
        # Physical Radius
        self.strut_radius = (thickness / 2.0) * unit_cell_size[0]

        # 2. Vectorized Lattice Generation
        unit_struts = get_lattice_struts(lattice_type)
        strut_template = np.array(unit_struts) * unit_cell_size 
        
        # Generate grid offsets
        ix, iy, iz = np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'
        )
        offsets = np.stack([ix, iy, iz], axis=-1).reshape(-1, 3) * unit_cell_size
        
        all_edges_geom = offsets[:, None, None, :] + strut_template[None, :, :, :]
        all_points = all_edges_geom.reshape(-1, 3)
        
        # 3. Merge Nodes
        unique_nodes, inverse = np.unique(np.round(all_points, decimals=6), axis=0, return_inverse=True)
        edges_indices = inverse.reshape(-1, 2)
        
        valid_mask = edges_indices[:, 0] != edges_indices[:, 1]
        edges_indices = edges_indices[valid_mask]
        
        self.graph_nodes = unique_nodes
        self.graph_edges = edges_indices
        
        print(f"[Graph] Generated {lattice_type} graph: {len(unique_nodes)} nodes, {len(edges_indices)} struts.")

        if compute_volume:
            # --- Auto-calculate Smooth Volume ---
            print("[Graph] Auto-generating voxel mesh for smooth volume calculation...")
            mesher = LatticeMesher(self.domain_size)
            points, cells = mesher.generate_voxel_mesh(nx, ny, nz, resolution=res, lattice_type=lattice_type, thickness=thickness)
            
            if points is not None:
                 try:
                    print("[Graph] Smoothing mesh in-memory...")
                    tmp_meshio = meshio.Mesh(points=points, cells=[("hexahedron", cells)])
                    pv = require_pyvista("smooth volume calculation")
                    pv_raw = pv.from_meshio(tmp_meshio)
                    raw_surf = pv_raw.extract_surface(algorithm='dataset_surface')
                    smoothed = raw_surf.smooth_taubin(
                        n_iter=100, 
                        pass_band=0.1, 
                        non_manifold_smoothing=True, 
                        normalize_coordinates=True
                    )
                    self.smooth_volume = smoothed.volume
                    print(f"[Graph] Computed smooth volume: {self.smooth_volume}")
                 except Exception as e:
                    print(f"[Graph] Warning: Smoothing/Volume calculation failed: {e}")
                    self.smooth_volume = 0.0
        else:
            self.smooth_volume = 0.0

        return self.graph_nodes, self.graph_edges
