import jax.numpy as jnp
from jax import jit

def _get_mu_K_shared(params, is_inc, default_nu=0.3):
    """
    Shared logic to derive shear modulus (mu) and bulk modulus (K).
    Uses jnp.where to handle tracer-based conditions.
    """
    E = params.get('E', 1e6)
    nu = params.get('nu', default_nu)
    
    mu = E / (2.0 * (1.0 + nu))
    
    # Calculate both possibilities
    safe_nu_high = jnp.minimum(nu, 0.498)
    K_high_limit = params.get('K', 1e9)
    K_phys_high = E / (3.0 * (1.0 - 2.0 * safe_nu_high))
    K_calc_high = jnp.maximum(K_phys_high, K_high_limit)
    
    K_calc_low = E / (3.0 * (1.0 - 2.0 * nu))
    
    # Selection logic using jnp.where for tracer compatibility
    condition = jnp.logical_or(is_inc, nu >= 0.499)
    K = jnp.where(condition, K_calc_high, K_calc_low)
    
    # Override if explicit mu and K are provided
    mu = jnp.where(jnp.logical_and('mu' in params, 'K' in params), params.get('mu', mu), mu)
    K = jnp.where(jnp.logical_and('mu' in params, 'K' in params), params.get('K', K), K)
    # Note: 'in params' is a python-level check, which is fine if the dict structure is static.
        
    return mu, K

def _psi_neohookean_shared(F, params, is_inc):
    mu, K = _get_mu_K_shared(params, is_inc)
    C = F.T @ F
    J = jnp.maximum(jnp.linalg.det(F), 1e-12)
    I1 = jnp.trace(C)
    I1_bar = (J**(-2.0/3.0)) * I1
    return (mu / 2.0) * (I1_bar - 3.0) + (K / 2.0) * (J - 1.0)**2

@jit
def psi_neohookean_compressible(F, params):
    return _psi_neohookean_shared(F, params, is_inc=False)

@jit
def psi_neohookean_incompressible(F, params):
    return _psi_neohookean_shared(F, params, is_inc=True)

def _psi_ogden_shared(F, params, is_inc):
    C = F.T @ F
    w, _ = jnp.linalg.eigh(C)
    w = jnp.clip(w, 1e-8, 1e12) # Safeguard eigenvalues
    lambdas = jnp.sqrt(w)
    J = jnp.clip(jnp.prod(lambdas), 1e-8, 1e12) # Safeguard volume ratio
    
    mu1 = params.get('mu1', 0.0)
    alpha1 = params.get('alpha1', 1.0)
    mu2 = params.get('mu2', 0.0)
    alpha2 = params.get('alpha2', 1.0)
    
    mu0 = mu1 + mu2
    
    # K calculation using jnp.where
    nu = params.get('nu', 0.3) # Default nu if missing
    
    safe_nu = jnp.minimum(nu, 0.498)
    K_high_val = params.get('K', 1e9)
    K_phys_high = 2.0 * mu0 * (1.0 + safe_nu) / (3.0 * (1.0 - 2.0 * safe_nu))
    K_calc_high = jnp.maximum(K_phys_high, K_high_val)
    
    K_calc_low = 2.0 * mu0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
    
    condition = jnp.logical_or(is_inc, nu >= 0.499)
    K = jnp.where(condition, K_calc_high, K_calc_low)
    
    # Overwrite K if explicitly provided in params and 'nu' is missing
    K = jnp.where(jnp.logical_and('K' in params, 'nu' not in params), params.get('K', K), K)
    
    def term_fn(m, a, lams, j_val):
        l_bar = lams * (j_val**(-1.0/3.0))
        return (2.0 * m / (a**2)) * (jnp.sum(jnp.power(l_bar, a)) - 3.0)
        
    w_dev1 = jnp.where(mu1 != 0.0, term_fn(mu1, alpha1, lambdas, J), 0.0)
    w_dev2 = jnp.where(mu2 != 0.0, term_fn(mu2, alpha2, lambdas, J), 0.0)
    w_vol = 0.5 * K * (J - 1.0)**2
    return w_dev1 + w_dev2 + w_vol

@jit
def psi_ogden_compressible(F, params):
    return _psi_ogden_shared(F, params, is_inc=False)

@jit
def psi_ogden_incompressible(F, params):
    return _psi_ogden_shared(F, params, is_inc=True)

def _psi_yeoh_shared(F, params, is_inc):
    C = F.T @ F
    J = jnp.maximum(jnp.linalg.det(F), 1e-12)
    I1 = jnp.trace(C)
    c1, c2, c3 = params.get('c1', 1.0), params.get('c2', 0.0), params.get('c3', 0.0)
    mu0 = 2.0 * c1

    nu = params.get('nu', 0.3)
    safe_nu = jnp.minimum(nu, 0.498)
    K_high_val = params.get('K', 1e9)
    K_phys_high = 2.0 * mu0 * (1.0 + safe_nu) / (3.0 * (1.0 - 2.0 * safe_nu))
    K_calc_high = jnp.maximum(K_phys_high, K_high_val)
    
    K_calc_low = 2.0 * mu0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
    
    condition = jnp.logical_or(is_inc, nu >= 0.499)
    K = jnp.where(condition, K_calc_high, K_calc_low)
    K = jnp.where(jnp.logical_and('K' in params, 'nu' not in params), params.get('K', K), K)

    I1_bar = (J**(-2.0/3.0)) * I1
    term = I1_bar - 3.0
    w_dev = c1 * term + c2 * term**2 + c3 * term**3
    w_vol = 0.5 * K * (J - 1.0)**2
    return w_dev + w_vol

@jit
def psi_yeoh_compressible(F, params):
    return _psi_yeoh_shared(F, params, is_inc=False)

@jit
def psi_yeoh_incompressible(F, params):
    return _psi_yeoh_shared(F, params, is_inc=True)
