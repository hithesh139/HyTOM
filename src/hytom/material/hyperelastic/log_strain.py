import jax.numpy as jnp
from jax import jit

def _get_mu_lambda_shared(params, is_inc):
    """
    Shared logic to derive Lamé parameters (mu, lambda) from E and nu.
    Handles 'is_inc' flag by enforcing high penalty lambda.
    """
    E = params.get('E', 1e6)
    nu = params.get('nu', 0.3)
    
    mu = E / (2.0 * (1.0 + nu))
    
    # Selection of lambda based on nu or is_inc flag
    # Case A: Physically derived lambda
    safe_nu_low = jnp.minimum(nu, 0.49) 
    lam_low = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    
    # Case B: High penalty lambda for nearly-incompressible behavior
    safe_nu_high = jnp.minimum(nu, 0.499)
    lam_high_val = params.get('lam', 1e9) # Default high penalty
    lam_phys_high = (E * safe_nu_high) / ((1.0 + safe_nu_high) * (1.0 - 2.0 * safe_nu_high))
    lam_high = jnp.maximum(lam_phys_high, lam_high_val)
    
    condition = jnp.logical_or(is_inc, nu >= 0.49)
    lam = jnp.where(condition, lam_high, lam_low)
    
    # Override if explicit mu and lam are provided
    mu = jnp.where(jnp.logical_and('mu' in params, 'lam' in params), params.get('mu', mu), mu)
    lam = jnp.where(jnp.logical_and('mu' in params, 'lam' in params), params.get('lam', lam), lam)
    
    return mu, lam

def _psi_neohookean_shared(F, params, is_inc):
    mu, lam = _get_mu_lambda_shared(params, is_inc)
    C = F.T @ F
    I1 = jnp.trace(C)
    det_F = jnp.linalg.det(F)
    J = jnp.maximum(det_F, 1e-12)
    ln_J = jnp.log(J)
    return (mu / 2.0) * (I1 - 3.0) - mu * ln_J + (lam / 2.0) * (ln_J)**2

@jit
def psi_neohookean_compressible(F, params):
    return _psi_neohookean_shared(F, params, is_inc=False)

@jit
def psi_neohookean_incompressible(F, params):
    return _psi_neohookean_shared(F, params, is_inc=True)

def _psi_ogden_shared(F, params, is_inc):
    C = F.T @ F
    w, _ = jnp.linalg.eigh(C)
    w = jnp.maximum(w, 1e-8)
    lambdas = jnp.sqrt(w)
    J = jnp.maximum(jnp.prod(lambdas), 1e-12)
    ln_J = jnp.log(J)
    
    mu1, alpha1 = params.get('mu1', 0.0), params.get('alpha1', 1.0)
    mu2, alpha2 = params.get('mu2', 0.0), params.get('alpha2', 1.0)
    
    def term_fn(m, a, lams):
        return (2.0 * m / (a**2)) * (jnp.sum(jnp.power(lams, a)) - 3.0)
        
    w_dev1 = jnp.where(mu1 != 0.0, term_fn(mu1, alpha1, lambdas), 0.0)
    w_dev2 = jnp.where(mu2 != 0.0, term_fn(mu2, alpha2, lambdas), 0.0)
    
    E, nu = params.get('E', 1e6), params.get('nu', 0.3)
    lam_low = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    lam_high_limit = params.get('lam', 1e9)
    safe_nu_high = jnp.minimum(nu, 0.499)
    lam_phys_high = (E * safe_nu_high) / ((1.0 + safe_nu_high) * (1.0 - 2.0 * safe_nu_high))
    lam_high = jnp.maximum(lam_phys_high, lam_high_limit)
    
    condition = jnp.logical_or(is_inc, nu >= 0.49)
    lam_eff = jnp.where(condition, lam_high, lam_low)
    lam_eff = jnp.where('lam' in params, params.get('lam', lam_eff), lam_eff)

    offset = jnp.where(mu1 != 0.0, 2.0 * mu1 / alpha1, 0.0) + \
             jnp.where(mu2 != 0.0, 2.0 * mu2 / alpha2, 0.0)
    
    return w_dev1 + w_dev2 - offset * ln_J + 0.5 * lam_eff * (ln_J)**2

@jit
def psi_ogden_compressible(F, params):
    return _psi_ogden_shared(F, params, is_inc=False)

@jit
def psi_ogden_incompressible(F, params):
    return _psi_ogden_shared(F, params, is_inc=True)

def _psi_yeoh_shared(F, params, is_inc):
    C = F.T @ F
    I1 = jnp.trace(C)
    det_F = jnp.linalg.det(F)
    J = jnp.maximum(det_F, 1e-12)
    ln_J = jnp.log(J)
    
    c1, c2, c3 = params.get('c1', 1.0), params.get('c2', 0.0), params.get('c3', 0.0)
    mu_eff = 2.0 * c1
    E, nu = params.get('E', 1e6), params.get('nu', 0.3)
    
    lam_low = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    lam_high_val = params.get('lam', 1e9)
    safe_nu_high = jnp.minimum(nu, 0.499)
    lam_phys_high = (E * safe_nu_high) / ((1.0 + safe_nu_high) * (1.0 - 2.0 * safe_nu_high))
    lam_high = jnp.maximum(lam_phys_high, lam_high_val)
    
    condition = jnp.logical_or(is_inc, nu >= 0.49)
    lam_eff = jnp.where(condition, lam_high, lam_low)
    
    term = I1 - 3.0
    w_dev = c1 * term + c2 * term**2 + c3 * term**3
    return w_dev - mu_eff * ln_J + 0.5 * lam_eff * (ln_J)**2

@jit
def psi_yeoh_compressible(F, params):
    return _psi_yeoh_shared(F, params, is_inc=False)

@jit
def psi_yeoh_incompressible(F, params):
    return _psi_yeoh_shared(F, params, is_inc=True)
