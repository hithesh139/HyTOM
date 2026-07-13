import pytest
import jax.numpy as jnp
import numpy as np
from hytom.macroscale.fea import FEAModel
from hytom.macroscale import NeuralHyperelasticSolver
from hytom.macroscale import NeuralMaterialConfig, SolverConfig

@pytest.fixture
def minimal_fea():
    """1-element cube FEA model."""
    nodes = np.array([
        [0,0,0], [1,0,0], [1,1,0], [0,1,0],
        [0,0,1], [1,0,1], [1,1,1], [0,1,1]
    ], dtype=float)
    conn = np.array([[0,1,2,3,4,5,6,7]], dtype=int)
    return FEAModel(nodes, conn)

def test_solver_force_control(minimal_fea, dummy_nn_model):
    """Verify equilibrium under prescribed forces."""
    mat_cfg = NeuralMaterialConfig(nn_model_dir=dummy_nn_model)
    solve_cfg = SolverConfig(bc_type="FORCE", max_iter=20)
    
    # Fix bottom nodes (0,1,2,3)
    fixed_dofs = jnp.ones(8*3)
    fixed_dofs = fixed_dofs.at[jnp.array([0,1,2,3,4,5,6,7,8,9,10,11])].set(0.0)
    
    solver = NeuralHyperelasticSolver(minimal_fea, mat_cfg, solve_cfg, fixed_dofs)
    
    rho = jnp.ones(1)
    u_guess = jnp.zeros(8*3)
    
    # Apply downward force on top nodes (4,5,6,7)
    f_ext = jnp.zeros(8*3)
    for n in [4, 5, 6, 7]:
        f_ext = f_ext.at[n*3 + 2].set(-10.0)
    
    u_sol, stats = solver.solve(rho, u_guess, f_ext)
    
    # Displacements should be negative in Z
    assert jnp.all(u_sol[jnp.array([14, 17, 20, 23])] < 0.0)
    assert stats['num_steps'] > 0

def test_solver_displacement_control(minimal_fea, dummy_nn_model):
    """Verify equilibrium under prescribed displacements."""
    mat_cfg = NeuralMaterialConfig(nn_model_dir=dummy_nn_model)
    # Important: Set bc_type to DISPLACEMENT
    solve_cfg = SolverConfig(bc_type="DISPLACEMENT", max_iter=20)
    
    # Fix bottom nodes AND top nodes (prescribing top nodes)
    fixed_dofs = jnp.ones(8*3)
    # Bottom: 0,1,2,3 (12 DOFs), Top: 4,5,6,7 (12 DOFs)
    # Actually, if we fix all nodes, we are prescribing everything.
    # Let's fix bottom and prescribe Z for top.
    all_indices = jnp.arange(8*3)
    bottom_dofs = jnp.array([0,1,2,3,4,5,6,7,8,9,10,11])
    top_z_dofs = jnp.array([14, 17, 20, 23])
    fixed_indices = jnp.concatenate([bottom_dofs, top_z_dofs])
    
    mask = jnp.ones(8*3).at[fixed_indices].set(0.0)
    
    solver = NeuralHyperelasticSolver(minimal_fea, mat_cfg, solve_cfg, mask)
    
    rho = jnp.ones(1)
    u_guess = jnp.zeros(8*3)
    
    # Prescribe -0.1 Z displacement for top nodes
    u_prescribed = jnp.zeros(8*3)
    for d in top_z_dofs:
        u_prescribed = u_prescribed.at[d].set(-0.1)
    
    # In DISPLACEMENT mode, f_ext acts as u_prescribed for fixed DOFs
    u_sol, stats = solver.solve(rho, u_guess, u_prescribed)
    
    # Check prescribed values
    for d in top_z_dofs:
        assert jnp.isclose(u_sol[d], -0.1, atol=1e-5)
    # Check bottom values (should be 0)
    for d in bottom_dofs:
        assert jnp.isclose(u_sol[d], 0.0, atol=1e-5)
    
    # Internal nodes (none here) would be found by minimization
