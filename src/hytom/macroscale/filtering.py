import jax
import jax.numpy as jnp
from jax.experimental import sparse
from jax import jit
import numpy as np
import scipy.spatial
from functools import partial

class DensityFilter:
    """
    Applies a spatial filter to density/sensitivities on the Coarse Grid.
    Uses a standard cone filter with radius `r`.
    """
    def __init__(self, width: float, height: float, length: float, pitch: float, radius: float):
        self.radius = radius
        self.nx = int(np.ceil(width / pitch))
        self.ny = int(np.ceil(height / pitch))
        self.nz = int(np.ceil(length / pitch))
        self.n_cells = self.nx * self.ny * self.nz
        
        self.H_mat, self.H_den = self._build_matrix(self.nx, self.ny, self.nz, pitch, radius)
        
    def _build_matrix(self, nx, ny, nz, pitch, r):
        print(f"  [Filter] Building Coarse Filter (Grid {nx}x{ny}x{nz}, Pitch {pitch}, R={r})...")
        x = (np.arange(nx) + 0.5) * pitch
        y = (np.arange(ny) + 0.5) * pitch
        z = (np.arange(nz) + 0.5) * pitch
        
        gx, gy, gz = np.meshgrid(x, y, z, indexing='ij')
        centroids = np.stack([gx.flatten(), gy.flatten(), gz.flatten()], axis=1)
        
        tree = scipy.spatial.cKDTree(centroids)
        pairs = tree.query_pairs(r, output_type='ndarray')
        n_dofs = self.n_cells
        
        if len(pairs) > 0:
            i = np.concatenate([pairs[:,0], pairs[:,1], np.arange(n_dofs)])
            j = np.concatenate([pairs[:,1], pairs[:,0], np.arange(n_dofs)])
        else:
            i, j = np.arange(n_dofs), np.arange(n_dofs)
            
        dists = np.linalg.norm(centroids[i] - centroids[j], axis=1)
        w = np.maximum(0, r - dists)
        
        indices = jnp.array(np.stack([i, j], axis=1))
        data = jnp.array(w)
        
        # JAX sparse matrix
        H = sparse.BCOO((data, indices), shape=(n_dofs, n_dofs))
        H_sum = H @ jnp.ones(n_dofs)
        return H, jnp.maximum(H_sum, 1e-9)

    @partial(jit, static_argnums=(0,))
    def apply(self, x: jax.Array) -> jax.Array:
        """Applies the filter: x_filt = (H @ x) / sum(H)."""
        return (self.H_mat @ x) / self.H_den

    @partial(jit, static_argnums=(0,))
    def apply_gradient(self, grad: jax.Array) -> jax.Array:
        """
        Applies the filter transpose for sensitivities: 
        grad_filt = H^T @ (grad / sum(H)) 
        Since H is symmetric, H^T = H.
        """
        return self.H_mat @ (grad / self.H_den)
