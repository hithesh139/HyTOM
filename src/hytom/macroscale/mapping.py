
import jax
import jax.numpy as jnp
from jax import jit
import numpy as np
from functools import partial

class LatticeMapper:
    """
    Handles mapping between the Coarse Design Grid (Lattice Unit Cells)
    and the Fine Analysis Mesh (Finite Elements).
    """
    def __init__(self, nodes: np.ndarray, conn: np.ndarray, lx: float, ly: float, lz: float, pitch: float):
        """
        Args:
            nodes: Mesh nodes (N_nodes, 3).
            conn: Mesh connectivity (N_elems, nodes_per_elem).
            lx: Domain dimension X.
            ly: Domain dimension Y.
            lz: Domain dimension Z.
            pitch: Lattice unit cell size.
        """
        self.lx, self.ly, self.lz = lx, ly, lz
        self.pitch = pitch
        
        # Grid Dimensions (Number of Unit Cells)
        self.nx_luc = int(np.ceil(lx / pitch))
        self.ny_luc = int(np.ceil(ly / pitch))
        self.nz_luc = int(np.ceil(lz / pitch))
        self.n_cells = self.nx_luc * self.ny_luc * self.nz_luc
        
        print(f"  [LatticeMapper] Grid: {self.nx_luc}x{self.ny_luc}x{self.nz_luc} ({self.n_cells} Cells, Pitch {pitch}mm)")
        
        # Map Elements to Lattice Cells
        self.elem_to_cell, self.cell_volumes = self._build_map(nodes, conn)
        
    def _build_map(self, nodes, conn):
        print("  [LatticeMapper] Building Element -> Cell Map...")
        centers = np.mean(nodes[conn], axis=1) # (N_elems, 3)
        
        # Determine Cell Indices
        idx_x = np.floor(centers[:, 0] / self.pitch).astype(int)
        idx_y = np.floor(centers[:, 1] / self.pitch).astype(int)
        idx_z = np.floor(centers[:, 2] / self.pitch).astype(int)
        
        idx_x = np.clip(idx_x, 0, self.nx_luc - 1)
        idx_y = np.clip(idx_y, 0, self.ny_luc - 1)
        idx_z = np.clip(idx_z, 0, self.nz_luc - 1)
        
        # Linear Indexing (x slowest)
        cell_ids = idx_x * (self.ny_luc * self.nz_luc) + idx_y * self.nz_luc + idx_z
        
        counts = np.bincount(cell_ids, minlength=self.n_cells)
        return jnp.array(cell_ids), counts

    @partial(jit, static_argnums=(0,))
    def map_to_fine(self, rho_coarse: jax.Array) -> jax.Array:
        """Projects coarse density variables (N_cells) to fine elements (N_elems)."""
        return rho_coarse[self.elem_to_cell]

    @partial(jit, static_argnums=(0,))
    def map_to_coarse_grad(self, sens_fine: jax.Array) -> jax.Array:
        """Aggregates fine sensitivities to coarse grid via summation."""
        return jax.ops.segment_sum(sens_fine, self.elem_to_cell, num_segments=self.n_cells)
