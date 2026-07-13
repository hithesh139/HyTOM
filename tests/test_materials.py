import pytest
import jax
import jax.numpy as jnp
from hytom.material.hyperelastic import get_hyperelastic_psi

@pytest.mark.parametrize("model", ["neohookean", "ogden", "yeoh"])
@pytest.mark.parametrize("formulation", ["abaqus_standard", "log_strain"])
@pytest.mark.parametrize("is_incompressible", [False, True])
def test_identity_energy(model, formulation, is_incompressible, params_neohookean, params_ogden, params_yeoh):
    """Verify that strain energy density is zero at the identity deformation gradient."""
    psi_fn = get_hyperelastic_psi(model, is_incompressible=is_incompressible, formulation=formulation)
    
    # Select appropriate parameters
    if model == "neohookean":
        params = params_neohookean
    elif model == "ogden":
        params = params_ogden
    else:
        params = params_yeoh
        
    F = jnp.eye(3)
    energy = psi_fn(F, params)
    
    assert jnp.allclose(energy, 0.0, atol=1e-7), f"Energy at identity should be 0 for {model}/{formulation}"

@pytest.mark.parametrize("model", ["neohookean", "ogden", "yeoh"])
@pytest.mark.parametrize("formulation", ["abaqus_standard", "log_strain"])
def test_positive_definiteness(model, formulation, params_neohookean, params_ogden, params_yeoh):
    """Verify that strain energy is positive for non-identity deformations."""
    psi_fn = get_hyperelastic_psi(model, is_incompressible=False, formulation=formulation)
    
    # Select appropriate parameters
    if model == "neohookean":
        params = params_neohookean
    elif model == "ogden":
        params = params_ogden
    else:
        params = params_yeoh
        
    # Uniaxial stretch
    F = jnp.diag(jnp.array([1.2, 0.9, 0.9]))
    energy = psi_fn(F, params)
    
    assert energy > 0.0, f"Energy should be positive for {model}/{formulation} under deformation"
    assert not jnp.isnan(energy), f"Energy should not be NaN for {model}/{formulation}"

def test_formulation_comparison(params_neohookean):
    """Verify that 'abaqus_standard' and 'log_strain' differ for compressible materials under large volume change."""
    # Compressible case
    params = params_neohookean.copy()
    params['nu'] = 0.3
    
    # Large volumetric deformation (compression)
    F = jnp.eye(3) * 0.8 
    
    psi_abaqus = get_hyperelastic_psi('neohookean', formulation='abaqus_standard')
    psi_log = get_hyperelastic_psi('neohookean', formulation='log_strain')
    
    val_abaqus = psi_abaqus(F, params)
    val_log = psi_log(F, params)
    
    # They should be significantly different due to the ln(J) vs (J-1)^2 terms
    assert not jnp.allclose(val_abaqus, val_log, rtol=1e-3)

@pytest.mark.parametrize("formulation", ["abaqus_standard", "log_strain"])
def test_stress_consistency(formulation, params_neohookean):
    """Verify that stress computed via auto-diff is physically reasonable."""
    psi_fn = get_hyperelastic_psi('neohookean', formulation=formulation)
    
    def stress_fn(F, p):
        # PK2 stress = dPsi/dE where E = 0.5(F^T F - I)
        # However, it's easier to differentiate w.r.t F and then convert
        # For simplicity, we just check dPsi/dF != 0
        return jax.grad(psi_fn)(F, p)
    
    F = jnp.diag(jnp.array([1.1, 1.0, 1.0]))
    P = stress_fn(F, params_neohookean)
    
    assert jnp.abs(P[0,0]) > 0.0, "Stress component should be non-zero under deformation"
    assert P[0,0] > 0.0, "Tensile stress expected for extension"

def test_volumetric_locking_prevention(params_neohookean):
    """Smoke test for incompressibility constraint handling."""
    psi_inc = get_hyperelastic_psi('neohookean', is_incompressible=True)
    
    F = jnp.diag(jnp.array([2.0, 0.5, 1.0])) # J = 1.0
    params = params_neohookean.copy()
    params['nu'] = 0.5 # Should be ignored anyway for incompressible
    
    energy = psi_inc(F, params)
    assert energy > 0.0
    assert not jnp.isinf(energy)
