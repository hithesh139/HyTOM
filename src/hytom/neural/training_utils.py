
import jax.numpy as jnp
from jax import jit

@jit
def calculate_green_lagrange_strain(F):
    """
    Computes Green-Lagrange Strain Tensor E = 0.5 * (F.T @ F - I)
    
    Args:
        F: Deformation Gradient (..., 3, 3)
        
    Returns:
        E: Green-Lagrange Strain (..., 3, 3)
    """
    I = jnp.eye(3)
    C = jnp.matmul(jnp.swapaxes(F, -1, -2), F) # F.T * F
    return 0.5 * (C - I)

@jit
def calculate_pk2_stress(F, P):
    """
    Computes Second Piola-Kirchhoff Stress S = inv(F) @ P
    
    Args:
        F: Deformation Gradient
        P: First Piola-Kirchhoff Stress
        
    Returns:
        S: PK2 Stress
    """
    F_inv = jnp.linalg.inv(F)
    return jnp.matmul(F_inv, P)
