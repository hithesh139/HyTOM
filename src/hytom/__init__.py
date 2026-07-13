from .utils.jax_utils import initialize_jax, get_optimal_workers

# Auto-initialize JAX when the package is imported
initialize_jax()

# Macroscale Components
from .macroscale.config import (
    NeuralMaterialConfig, NeuralOptimizationConfig,
    SolidMaterialConfig, SolidOptimizationConfig,
    SolverConfig, ProblemConfig
)
from .macroscale.neural_solver import NeuralHyperelasticSolver
from .macroscale.solid_solver import SolidHyperelasticSolver
from .macroscale.neural_app import NeuralApp
from .macroscale.solid_app import SolidApp

# Shared Components
from .macroscale.fea import FEAModel, ConstitutiveLaws

# Aliases for backward compatibility
OptimizationConfig = NeuralOptimizationConfig
HyTOMApp = NeuralApp

__all__ = [
    "NeuralMaterialConfig", "NeuralOptimizationConfig",
    "SolidMaterialConfig", "SolidOptimizationConfig",
    "SolverConfig", "ProblemConfig",
    "FEAModel", "ConstitutiveLaws",
    "NeuralHyperelasticSolver", "SolidHyperelasticSolver",
    "NeuralApp", "SolidApp",
    "HyTOMApp", "OptimizationConfig",
    "initialize_jax",
    "get_optimal_workers"
]
