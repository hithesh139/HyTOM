import pytest
import jax.numpy as jnp
from hytom.microscale.homogenization import VoxelHomogenization

# Fix unit_cube_mesh usage (comes from conftest)
def test_init_properties(unit_cube_mesh):
    """Verify solver initialization and basic properties."""
    nodes, connectivity = unit_cube_mesh
    solver = VoxelHomogenization(nodes, connectivity)
    
    assert solver.num_nodes == 8
    assert solver.num_elems == 1
    assert solver.num_active_dofs > 0
    assert solver.volume == 1.0
    assert solver.material_fn is not None

def test_energy_zero_strain(unit_cube_mesh):
    """Energy at identity deformation should be zero (Neo-Hookean default)."""
    nodes, connectivity = unit_cube_mesh
    solver = VoxelHomogenization(nodes, connectivity)
    
    w_reduced = jnp.zeros(solver.num_active_dofs * 3)
    F_macro = jnp.eye(3)
    
    energy = solver.total_energy(w_reduced, F_macro)
    assert jnp.isclose(energy, 0.0, atol=1e-6)

@pytest.mark.parametrize("model", ["neohookean", "ogden", "yeoh"])
@pytest.mark.parametrize("solver_type", ['jaxopt_lbfgs', 'optimistix_lbfgs', 'optimistix_cg'])
def test_solve_path_jax_solvers(unit_cube_mesh, model, solver_type):
    """Test standard JAX-based solvers across all material models."""
    nodes, connectivity = unit_cube_mesh
    material_params = {'model': model}
    solver = VoxelHomogenization(nodes, connectivity, material_params=material_params, solver=solver_type)
    
    F_target = jnp.array([[1.05, 0, 0], [0, 0.95, 0], [0, 0, 1.0]])
    
    # Solve for 2 steps
    n_steps = 2
    results = solver.solve_path(F_target, n_steps=n_steps, solver_maxiter=50)
    # results = (w, F, Psi, PK1, PK2, Cauchy, J, J_micro, Iters, Errs)
    w, F, Psi, PK1, PK2, Cauchy, J, J_micro, Iters, Errs = results
    
    assert Psi.shape == (n_steps,) 
    assert Psi[-1] > 0
    assert jnp.all(J > 0)

def test_solve_path_amg(unit_cube_mesh):
    """Specifically test the Newton-AMG solver path."""
    try:
        import pyamg
    except ImportError:
        pytest.skip("pyamg not installed, skipping AMG solver test")
        
    nodes, connectivity = unit_cube_mesh
    solver = VoxelHomogenization(nodes, connectivity, solver='amg')
    
    F_target = jnp.array([[1.05, 0, 0], [0, 1, 0], [0, 0, 1]])
    results = solver.solve_path(F_target, n_steps=1)
    
    w, F, Psi, PK1, PK2, Cauchy, J, J_micro, Iters, Errs = results
    assert Psi[1] > 0
    assert J[1] > 0

def test_solver_consistency(unit_cube_mesh):
    """Ensure different solvers yield consistent results."""
    nodes, connectivity = unit_cube_mesh
    F_target = jnp.array([[1.02, 0, 0], [0, 1, 0], [0, 0, 1]])
    
    s1 = VoxelHomogenization(nodes, connectivity, solver='jaxopt_lbfgs')
    res1 = s1.solve_path(F_target, n_steps=1, solver_maxiter=100)
    
    s2 = VoxelHomogenization(nodes, connectivity, solver='optimistix_lbfgs')
    res2 = s2.solve_path(F_target, n_steps=1, solver_maxiter=100)
    
    # Psi results (target step)
    psi1 = res1[2][1]
    psi2 = res2[2][1]
    
    assert jnp.allclose(psi1, psi2, rtol=1e-4)
