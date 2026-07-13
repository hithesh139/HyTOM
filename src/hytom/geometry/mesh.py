
import numpy as np
from .lattice import get_lattice_struts

def _point_segment_distance(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Calculate the minimum distance from points P to line segment AB.
    
    Args:
        P: Point(s) of shape (..., 3)
        A: Start point of segment, shape (3,)
        B: End point of segment, shape (3,)
        
    Returns:
        Minimum distance(s) from P to segment AB.
    """
    AB = B - A
    AP = P - A
    len_sq = np.sum(AB**2)
    if len_sq == 0: return np.linalg.norm(AP, axis=-1)
    t = np.sum(AP * AB, axis=-1) / len_sq
    t = np.clip(t, 0.0, 1.0)
    closest = A + (t[..., None] * AB)
    return np.linalg.norm(P - closest, axis=-1)

class LatticeMesher:
    def __init__(self, domain_size: float = 1.0):
        """
        Initializes the LatticeMesher.

        Args:
            domain_size: Physical size of the cubic domain.
        """
        self.domain_size = domain_size
        self.points = None
        self.cells = None
        self.nx = 0; self.ny = 0; self.nz = 0
        self.res = 0; self.radius_param = 0
        self.lattice_type = ""
        self.voxel_size = 0

    def generate_voxel_mesh(self, nx: int, ny: int, nz: int, resolution: int, lattice_type: str, thickness: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates a voxel mesh of the specified lattice type.

        Args:
            nx: Number of unit cells in x direction.
            ny: Number of unit cells in y direction.
            nz: Number of unit cells in z direction.
            resolution: Number of voxels per unit cell.
            lattice_type: Type of lattice.
            thickness: Relative thickness of struts (0 < thickness < 1).
        
        Returns:
            points: Array of mesh points.
            cells: Array of mesh cells.
        """
        self.nx, self.ny, self.nz = nx, ny, nz
        self.res = resolution
        self.radius_param = radius = thickness / 2.0
        self.lattice_type = lattice_type
        
        vox_x, vox_y, vox_z = nx*resolution, ny*resolution, nz*resolution
        self.voxel_size = self.domain_size / vox_x 
        
        x = np.linspace(0, nx, vox_x, endpoint=False) + 0.5/resolution
        y = np.linspace(0, ny, vox_y, endpoint=False) + 0.5/resolution
        z = np.linspace(0, nz, vox_z, endpoint=False) + 0.5/resolution
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        X_local, Y_local, Z_local = X % 1.0, Y % 1.0, Z % 1.0
        points_local = np.stack([X_local, Y_local, Z_local], axis=-1)
        
        struts = get_lattice_struts(lattice_type)
        min_dist = np.full(X.shape, np.inf)
        
        for (p1, p2) in struts:
            d = _point_segment_distance(points_local, p1, p2)
            min_dist = np.minimum(min_dist, d)
            
        mask = min_dist < radius
        active_indices = np.argwhere(mask)
        
        node_offsets = np.array([
            [0,0,0], [1,0,0], [1,1,0], [0,1,0],
            [0,0,1], [1,0,1], [1,1,1], [0,1,1]
        ]) * self.voxel_size
        
        voxel_origins = active_indices * self.voxel_size 
        element_nodes = voxel_origins[:, None, :] + node_offsets[None, :, :]
        all_points = element_nodes.reshape(-1, 3)
        unique_points, inverse_indices = np.unique(all_points.round(decimals=8), axis=0, return_inverse=True)
        
        self.points = unique_points
        self.cells = inverse_indices.reshape(-1, 8)
        
        print(f"[Geometry] Generated {lattice_type.upper()} mesh: {len(self.cells)} elements.")
        return self.points, self.cells
