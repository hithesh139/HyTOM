
import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Sequence

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

class HyperElasticMLP(nn.Module):
    """
    Multi-Layer Perceptron approximating the Strain Energy Density Function Psi(E, vf).
    
    Attributes:
        hidden_dims (Sequence[int]): List of hidden layer dimensions (e.g., [64, 64]).
    """
    hidden_dims: Sequence[int] = (64, 64, 64)

    @nn.compact
    def __call__(self, E_flat: jnp.ndarray, vf: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass.
        
        Args:
            E_flat: Flattened Green-Lagrange Strain components. Shape (batch, 9).
            vf: Volume Fraction. Shape (batch, 1).
            
        Returns:
            jnp.ndarray: Scalar Strain Energy Density Psi. Shape (batch, 1).
        """
        # Concatenate inputs: E_flat (batch, 9) + vf (batch, 1) -> (batch, 10)
        x = jnp.concatenate([E_flat, vf], axis=-1)
        
        for dim in self.hidden_dims:
            # Dense Layer
            x = nn.Dense(dim, dtype=jnp.float64)(x)
            # Softplus Activation: Continuous first and second derivatives are essential 
            # for smooth stress and tangent modulus predictions.
            x = nn.softplus(x)
            
        # Output Layer: Scalar Energy Density
        # Initialized with zeros to provide a neutral starting point for training.
        psi = nn.Dense(1, dtype=jnp.float64, kernel_init=nn.initializers.zeros)(x)
        return psi
