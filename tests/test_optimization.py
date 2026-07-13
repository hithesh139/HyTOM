import pytest
import os
import jax.numpy as jnp
import numpy as np
from hytom.macroscale import NeuralApp as HyTOMApp
from hytom.macroscale import NeuralOptimizationConfig as OptimizationConfig, SolverConfig, NeuralMaterialConfig
from hytom.macroscale.fea import FEAModel
from hytom.macroscale import NeuralHyperelasticSolver
from hytom.macroscale.mapping import LatticeMapper
from hytom.macroscale.filtering import DensityFilter
from hytom.neural.surrogate import SurrogateModel


@pytest.fixture
def hytom_app(dummy_nn_model, tmp_path):
    """Setup a minimal HyTOMApp for testing."""
    # 1. Configs
    opt_cfg = OptimizationConfig(target_vol=0.5, n_load_steps=1, max_iter_per_step=2)
    solve_cfg = SolverConfig(max_iter=10)
    mat_cfg = NeuralMaterialConfig(nn_model_dir=dummy_nn_model)
    
    # 2. FEA Model (2x2x2 nodes = 1 element)
    nodes = np.array([
        [0,0,0], [1,0,0], [1,1,0], [0,1,0],
        [0,0,1], [1,0,1], [1,1,1], [0,1,1]
    ], dtype=float)
    conn = np.array([[0,1,2,3,4,5,6,7]], dtype=int)
    fea = FEAModel(nodes, conn)
    
    # 3. Components
    fixed_dofs = jnp.ones(nodes.shape[0]*3)
    # Fix the bottom nodes (0,1,2,3)
    fixed_dofs = fixed_dofs.at[jnp.array([0,1,2,3,4,5,6,7,8,9,10,11])].set(0.0)
    
    solver = NeuralHyperelasticSolver(fea, mat_cfg, solve_cfg, fixed_dofs)
    # LatticeMapper(nodes, conn, lx, ly, lz, pitch)
    mapper = LatticeMapper(nodes, conn, lx=1.0, ly=1.0, lz=1.0, pitch=1.0)
    filter_obj = DensityFilter(width=1.0, height=1.0, length=1.0, pitch=1.0, radius=1.5)
    
    output_dir = tmp_path / "results"
    app = HyTOMApp(solver, mapper, filter_obj, opt_cfg, output_dir=str(output_dir))
    return app

def test_app_init(hytom_app):
    """Verify application initialization."""
    assert hytom_app.solver is not None
    assert hytom_app.optimizer is not None
    assert os.path.exists(hytom_app.out_dir)

@pytest.mark.parametrize("optimizer_type", ["MMA", "OC"])
def test_app_run_smoke(dummy_nn_model, tmp_path, optimizer_type):
    """Smoke test for the full optimization run across different optimizers."""
    # 1. Configs
    opt_cfg = OptimizationConfig(target_vol=0.5, n_load_steps=1, max_iter_per_step=2, optimizer_type=optimizer_type)
    solve_cfg = SolverConfig(max_iter=10)
    mat_cfg = NeuralMaterialConfig(nn_model_dir=dummy_nn_model)
    
    # 2. FEA Model
    nodes = np.array([
        [0,0,0], [1,0,0], [1,1,0], [0,1,0],
        [0,0,1], [1,0,1], [1,1,1], [0,1,1]
    ], dtype=float)
    conn = np.array([[0,1,2,3,4,5,6,7]], dtype=int)
    fea = FEAModel(nodes, conn)
    
    # 3. Components
    fixed_dofs = jnp.ones(nodes.shape[0]*3)
    fixed_dofs = fixed_dofs.at[jnp.array([0,1,2,3,4,5,6,7,8,9,10,11])].set(0.0)
    
    solver = NeuralHyperelasticSolver(fea, mat_cfg, solve_cfg, fixed_dofs)
    mapper = LatticeMapper(nodes, conn, lx=1.0, ly=1.0, lz=1.0, pitch=1.0)
    filter_obj = DensityFilter(width=1.0, height=1.0, length=1.0, pitch=1.0, radius=1.5)
    
    output_dir = tmp_path / f"results_{optimizer_type}"
    app = HyTOMApp(solver, mapper, filter_obj, opt_cfg, output_dir=str(output_dir))
    
    # Define a simple force load
    f_ext = jnp.zeros(nodes.shape[0]*3)
    for n in [4, 5, 6, 7]:
        f_ext = f_ext.at[n*3 + 2].set(-10.0)
    
    # Run the app
    rho_opt = app.run(f_ext)
    
    assert rho_opt.shape == (1,)
    assert jnp.all(rho_opt >= 0.0)
    assert jnp.all(rho_opt <= 1.0)
    assert len(app.obj_history) > 0

@pytest.mark.parametrize("n_steps", [1, 2])
def test_app_run_multi_step(dummy_nn_model, tmp_path, n_steps):
    """Verify that multi-load-step optimization runs correctly."""
    opt_cfg = OptimizationConfig(
        target_vol=0.5, 
        n_load_steps=n_steps, 
        max_iter_per_step=1,
        save_vtu=False # Disable for speed
    )
    solve_cfg = SolverConfig(max_iter=5)
    mat_cfg = NeuralMaterialConfig(nn_model_dir=dummy_nn_model)
    
    nodes = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0], [0,0,1], [1,0,1], [1,1,1], [0,1,1]], dtype=float)
    conn = np.array([[0,1,2,3,4,5,6,7]], dtype=int)
    fea = FEAModel(nodes, conn)
    
    fixed_dofs = jnp.ones(8*3).at[jnp.arange(12)].set(0.0)
    solver = NeuralHyperelasticSolver(fea, mat_cfg, solve_cfg, fixed_dofs)
    mapper = LatticeMapper(nodes, conn, lx=1.0, ly=1.0, lz=1.0, pitch=1.0)
    filter_obj = DensityFilter(width=1.0, height=1.0, length=1.0, pitch=1.0, radius=1.5)
    
    app = HyTOMApp(solver, mapper, filter_obj, opt_cfg, output_dir=str(tmp_path / f"multi_{n_steps}"))
    
    f_ext = jnp.zeros(8*3).at[jnp.array([14, 17, 20, 23])].set(-5.0)
    rho_opt = app.run(f_ext)
    
    assert rho_opt.shape == (1,)
    assert len(app.obj_history) >= n_steps
