import pytest
import numpy as np
import jax
import jax.numpy as jnp
import os
import shutil
from hytom.neural.models import HyperElasticMLP
from hytom.neural.dataset import HomogenizationDataset
from hytom.neural.surrogate import SurrogateModel

@pytest.fixture
def mock_dataset(tmp_path):
    """Creates a small mock dataset for testing."""
    data_file = tmp_path / "mock_data.npz"
    N = 15
    # Generate random strains (symmetric)
    E = np.random.rand(N, 3, 3) * 0.1
    E = 0.5 * (E + E.transpose(0, 2, 1))
    
    # Random volume fractions and energies
    vf = np.random.rand(N, 1) * 0.5 + 0.1
    Psi = np.random.rand(N, 1) * 1e6
    PK2 = np.random.rand(N, 3, 3) * 1e6
    
    np.savez(data_file, E=E, vf=vf, Psi=Psi, PK2=PK2)
    return str(data_file)

def test_mlp_forward_pass():
    """Verify that the HyperElasticMLP can perform a forward pass."""
    model = HyperElasticMLP(hidden_dims=(16, 16))
    
    # 5 samples, E is flattened (9), vf is scalar (1)
    E = jnp.zeros((5, 9))
    vf = jnp.zeros((5, 1))
    
    key = jax.random.PRNGKey(0)
    variables = model.init(key, E, vf)
    psi = model.apply(variables, E, vf)
    
    assert psi.shape == (5, 1)
    assert not jnp.isnan(psi).any()

def test_dataset_io(mock_dataset):
    """Test loading and splitting of the HomogenizationDataset."""
    dataset = HomogenizationDataset(mock_dataset)
    assert dataset.data['E'].shape == (15, 3, 3)
    assert dataset.data['vf'].shape == (15, 1)
    assert 'E_scale' in dataset.stats
    
    train, test = dataset.get_train_test_split(split_ratio=0.8)
    # 15 * 0.8 = 12
    assert train['E'].shape[0] == 12
    assert test['E'].shape[0] == 3

def test_surrogate_training_smoke(mock_dataset, tmp_path):
    """Smoke test for the full surrogate training loop."""
    dataset = HomogenizationDataset(mock_dataset)
    surrogate = SurrogateModel(hidden_dims=[8, 8])
    
    # Very short training
    output_dir = tmp_path / "model"
    best_loss = surrogate.train(dataset, output_dir=str(output_dir), epochs=2, batch_size=4)
    
    assert best_loss > 0
    assert os.path.exists(output_dir / "surrogate_params.pkl")
    assert os.path.exists(output_dir / "config.json")

def test_surrogate_inference(mock_dataset, tmp_path):
    """Test loading and prediction with a SurrogateModel."""
    dataset = HomogenizationDataset(mock_dataset)
    surrogate = SurrogateModel(hidden_dims=[8, 8])
    output_dir = tmp_path / "model"
    surrogate.train(dataset, output_dir=str(output_dir), epochs=1)
    
    # Load into a new instance
    new_surrogate = SurrogateModel()
    new_surrogate.load(str(output_dir))
    
    E = jnp.zeros((2, 3, 3))
    vf = jnp.ones((2, 1)) * 0.5
    
    psi, S = new_surrogate.predict(E, vf)
    assert psi.shape == (2, 1)
    assert S.shape == (2, 3, 3)
    # At zero strain, energy and stress should be near zero for initialized models
    assert jnp.allclose(psi, 0.0, atol=1e-1) # PINN initialized to zero energy
