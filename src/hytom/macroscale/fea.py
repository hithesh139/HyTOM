import jax
import jax.numpy as jnp
from jax import vmap, jit
from jax.lax import cond
import numpy as np
from hytom.material import ConstitutiveLaws


class MathKernels:
    """
    Stateless, JIT-compiled math utility functions.
    """

    @staticmethod
    def heaviside_proj(x: jax.Array, beta: float, eta: float = 0.5) -> jax.Array:
        """Applies Heaviside projection to density field."""
        return (jnp.tanh(beta * eta) + jnp.tanh(beta * (x - eta))) / (jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta)))

    @staticmethod
    def heaviside_deriv(x: jax.Array, beta: float, eta: float = 0.5) -> jax.Array:
        """Derivative of Heaviside projection."""
        return beta * (1.0 - jnp.tanh(beta * (x - eta))**2) / (jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta)))

class FEAModel:
    """
    Finite Element Model Container.
    Pre-computes geometric mappings (Jacobians, Shape function derivatives) used 
    for element integration.
    """
    def __init__(self, nodes: np.ndarray, conn: np.ndarray):
        self.nodes = jnp.array(nodes)
        self.conn = jnp.array(conn)
        self.n_elems = len(conn)
        self.dn_dxi = self._compute_shape_grads_local()
        self.dN_dX_elems, self.detJ_elems = self._precompute_geometric_data()
        # Sum of detJ * 8 gauss pts (weights=1.0)
        self.total_volume = float(jnp.sum(self.detJ_elems))

    def _compute_shape_grads_local(self) -> jax.Array:
        """Computes shape function derivatives in local (natural) coordinates."""
        pt = 1.0 / np.sqrt(3)
        pts = jnp.array([-pt, pt])
        xi, eta, zeta = jnp.meshgrid(pts, pts, pts, indexing='ij')
        xi, eta, zeta = xi.flatten(), eta.flatten(), zeta.flatten()
        
        signs = jnp.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                           [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
                           
        def kernel(r, s, t):
            dN_dr = 0.125 * signs[:,0] * (1 + s*signs[:,1]) * (1 + t*signs[:,2])
            dN_ds = 0.125 * signs[:,1] * (1 + r*signs[:,0]) * (1 + t*signs[:,2])
            dN_dt = 0.125 * signs[:,2] * (1 + r*signs[:,0]) * (1 + s*signs[:,1])
            return jnp.stack([dN_dr, dN_ds, dN_dt], axis=1)
        return vmap(kernel)(xi, eta, zeta)

    def _precompute_geometric_data(self):
        """Pre-computes dN/dX (global derivatives) and det(J) for all elements."""
        print("  [FEA] Pre-computing Geometric Mappings...")
        nodes_elems = self.nodes[self.conn]
        
        def elem_map(coords):
            J_mats = jnp.einsum('gna,nb->gab', self.dn_dxi, coords)
            detJ = jnp.linalg.det(J_mats)
            invJ = jnp.linalg.inv(J_mats)
            dN_dX = jnp.einsum('gna,gab->gnb', self.dn_dxi, invJ)
            return dN_dX, detJ
            
        return vmap(elem_map)(nodes_elems)
