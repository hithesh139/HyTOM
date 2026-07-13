from .hyperelastic import get_hyperelastic_psi
from .constitutive import ConstitutiveLaws
from .presets import (
    NEOHOOKEAN_DEFAULT, 
    NEOHOOKEAN_RUBBER_MEDIUM, 
    NEOHOOKEAN_RUBBER_SOFT, 
    OGDEN_DEFAULT, 
    YEOH_DEFAULT
)

def get_psi_fn(model_name, is_incompressible=False, formulation='abaqus_standard'):
    """
    Main entry point for obtaining material model functions.
    This can be expanded to include linear, damage, etc.
    """
    # For now, we assume everything is hyperelastic
    return get_hyperelastic_psi(model_name, is_incompressible, formulation)
