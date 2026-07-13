import jax
import jax.numpy as jnp
from jax import jit
from jax.lax import cond
from jaxtyping import Float, Array
from typing import Optional, Union, Dict, Any
from .hyperelastic import get_hyperelastic_psi
from ..utils.registry import material_registry

@material_registry.register("NEOHOOKEAN")
@jit
def neohookean(
    F: Float[Array, "3 3"], 
    mu: float = 1e6, 
    lam: float = 1e6, 
    kapp: float = 1e9, 
    is_incompressible: bool = False, 
    formulation: str = 'abaqus_standard'
) -> Float[Array, ""]:
    """
    Neo-Hookean model wrapper for FEA and Homogenization.

    Parameters
    ----------
    F : Float[Array, "3 3"]
        Deformation gradient tensor.
    mu : float, optional
        Shear modulus, by default 1e6.
    lam : float, optional
        First Lamé parameter, by default 1e6.
    kapp : float, optional
        Bulk modulus, by default 1e9.
    is_incompressible : bool, optional
        Whether to use the incompressible formulation, by default False.
    formulation : str, optional
        Constitutive formulation type ('abaqus_standard' or 'log_strain'), by default 'abaqus_standard'.

    Returns
    -------
    Float[Array, ""]
        Strain energy density.
    """
    params = {'mu': mu, 'lam': lam, 'K': kapp}
    
    # Accessing the registry
    psi_incomp = get_hyperelastic_psi('neohookean', True, formulation)
    psi_comp = get_hyperelastic_psi('neohookean', False, formulation)
    
    return cond(is_incompressible, 
                lambda: psi_incomp(F, params), 
                lambda: psi_comp(F, params))

@material_registry.register("OGDEN")
@jit
def ogden(
    F: Float[Array, "3 3"], 
    mus: Float[Array, "N"], 
    alphas: Float[Array, "N"], 
    kapp: float = 1e9, 
    is_incompressible: bool = False, 
    formulation: str = 'abaqus_standard'
) -> Float[Array, ""]:
    """
    Ogden model wrapper.

    Parameters
    ----------
    F : Float[Array, "3 3"]
        Deformation gradient tensor.
    mus : Float[Array, "N"]
        Shear moduli for each Ogden term.
    alphas : Float[Array, "N"]
        Exponents for each Ogden term.
    kapp : float, optional
        Bulk modulus, by default 1e9.
    is_incompressible : bool, optional
        Whether to use the incompressible formulation, by default False.
    formulation : str, optional
        Constitutive formulation type, by default 'abaqus_standard'.

    Returns
    -------
    Float[Array, ""]
        Strain energy density.
    """
    params = {
        'mu1': mus[0] if mus.shape[0] > 0 else 0.0,
        'alpha1': alphas[0] if alphas.shape[0] > 0 else 1.0,
        'mu2': mus[1] if mus.shape[0] > 1 else 0.0,
        'alpha2': alphas[1] if alphas.shape[0] > 1 else 1.0,
        'K': kapp
    }
    psi_incomp = get_hyperelastic_psi('ogden', True, formulation)
    psi_comp = get_hyperelastic_psi('ogden', False, formulation)
    
    return cond(is_incompressible,
                lambda: psi_incomp(F, params),
                lambda: psi_comp(F, params))

@material_registry.register("YEOH")
@jit
def yeoh(
    F: Float[Array, "3 3"], 
    cs: Float[Array, "N"], 
    kapp: float = 1e9, 
    is_incompressible: bool = False, 
    formulation: str = 'abaqus_standard'
) -> Float[Array, ""]:
    """
    Yeoh model wrapper.

    Parameters
    ----------
    F : Float[Array, "3 3"]
        Deformation gradient tensor.
    cs : Float[Array, "N"]
        Material coefficients (C10, C20, C30).
    kapp : float, optional
        Bulk modulus, by default 1e9.
    is_incompressible : bool, optional
        Whether to use the incompressible formulation, by default False.
    formulation : str, optional
        Constitutive formulation type, by default 'abaqus_standard'.

    Returns
    -------
    Float[Array, ""]
        Strain energy density.
    """
    params = {
        'c1': cs[0] if cs.shape[0] > 0 else 1.0,
        'c2': cs[1] if cs.shape[0] > 1 else 0.0,
        'c3': cs[2] if cs.shape[0] > 2 else 0.0,
        'K': kapp
    }
    psi_incomp = get_hyperelastic_psi('yeoh', True, formulation)
    psi_comp = get_hyperelastic_psi('yeoh', False, formulation)
    
    return cond(is_incompressible,
                lambda: psi_incomp(F, params),
                lambda: psi_comp(F, params))

class ConstitutiveLaws:
    """
    Unified registry and interface for material constitutive models.
    Supports both microscale homogenization and macroscale FEA.
    """
    
    @staticmethod
    def neohookean(*args, **kwargs):
        return neohookean(*args, **kwargs)

    @staticmethod
    def ogden(*args, **kwargs):
        return ogden(*args, **kwargs)

    @staticmethod
    def yeoh(*args, **kwargs):
        return yeoh(*args, **kwargs)

    @staticmethod
    def get_psi(F: Float[Array, "3 3"], mat_type: str, **kwargs) -> Float[Array, ""]:
        """
        Generic entry point for obtaining strain energy density.

        Parameters
        ----------
        F : Float[Array, "3 3"]
            Deformation gradient tensor.
        mat_type : str
            Type of material model (e.g., 'NEOHOOKEAN', 'OGDEN').
        **kwargs : dict
            Additional material parameters (mu, lam, kapp, is_incompressible, etc.).

        Returns
-------
        Float[Array, ""]
            Strain energy density.

        Raises
-------
        ValueError
            If the material type is unsupported.
        """
        model_fn = material_registry.get(mat_type)
        return model_fn(F, **kwargs)
