import pytest
import numpy as np
import jax.numpy as jnp
from hytom.material.hyperelastic import get_hyperelastic_psi

@pytest.fixture
def unit_cube_mesh():
    """Returns nodes and connectivity for a single unit cube (hexahedron)."""
    nodes = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
    ], dtype=float)
    connectivity = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int)
    return nodes, connectivity

@pytest.fixture
def params_neohookean():
    """Neo-Hookean material parameters."""
    return {'E': 10e6, 'nu': 0.3}

@pytest.fixture
def params_ogden():
    """Ogden material parameters (2-term)."""
    return {
        'mu1': 0.5e6, 'alpha1': 2.0,
        'mu2': -0.2e6, 'alpha2': -2.0,
        'D1': 1e-7
    }

@pytest.fixture
def params_yeoh():
    """Yeoh material parameters (3-term)."""
    return {
        'c1': 0.5e6, 'c2': -0.05e6, 'c3': 0.01e6,
        'd1': 1e-7
    }

@pytest.fixture
def identity_F():
    """Identity deformation gradient."""
    return jnp.eye(3)

@pytest.fixture
def simple_shear_F():
    """Simple shear deformation gradient."""
    return jnp.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

@pytest.fixture
def uniaxial_strain_F():
    """Uniaxial strain deformation gradient (10% extension)."""
    return jnp.diag(jnp.array([1.1, 1.0, 1.0]))

@pytest.fixture
def dummy_nn_model(tmp_path):
    """Creates a dummy trained surrogate model for testing."""
    from hytom.neural.surrogate import SurrogateModel
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    
    # Create a surrogate and save it
    surrogate = SurrogateModel(hidden_dims=[4, 4])
    # Dummy stats
    surrogate.norm_stats = {
        'E_scale': 1.0, 'vf_min': 0.0, 'vf_range': 1.0,
        'Psi_min': 0.0, 'Psi_range': 1.0
    }
    # Initialize params
    import jax
    dummy_E = jnp.zeros((1, 9))
    dummy_vf = jnp.zeros((1, 1))
    variables = surrogate.model.init(jax.random.PRNGKey(0), dummy_E, dummy_vf)
    surrogate.params = variables['params']
    
    surrogate.save(str(model_dir))
    return str(model_dir)
