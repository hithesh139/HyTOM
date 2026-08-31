import jax.numpy as jnp
from jax import jit

@jit
def calculate_green_lagrange_strain(F: jnp.ndarray) -> jnp.ndarray:
    """Computes Green-Lagrange Strain Tensor E = 0.5 * (F.T @ F - I).

    Args:
        F (jnp.ndarray): Deformation Gradient of shape (..., 3, 3).

    Returns:
        E (jnp.ndarray): Green-Lagrange Strain of shape (..., 3, 3).
    """
    I = jnp.eye(3)
    C = jnp.matmul(jnp.swapaxes(F, -1, -2), F)  # F.T * F
    return 0.5 * (C - I)

@jit
def calculate_pk2_stress(F: jnp.ndarray, P: jnp.ndarray) -> jnp.ndarray:
    """Computes Second Piola-Kirchhoff Stress S = inv(F) @ P.

    Args:
        F (jnp.ndarray): Deformation Gradient of shape (..., 3, 3).
        P (jnp.ndarray): First Piola-Kirchhoff Stress of shape (..., 3, 3).

    Returns:
        S (jnp.ndarray): PK2 Stress of shape (..., 3, 3).
    """
    F_inv = jnp.linalg.inv(F)
    return jnp.matmul(F_inv, P)

