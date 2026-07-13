from . import abaqus_standard, log_strain

MATERIAL_MODELS = {
    'neohookean': {
        'abaqus_standard': {
            'compressible': abaqus_standard.psi_neohookean_compressible,
            'incompressible': abaqus_standard.psi_neohookean_incompressible
        },
        'log_strain': {
            'compressible': log_strain.psi_neohookean_compressible,
            'incompressible': log_strain.psi_neohookean_incompressible
        }
    },
    'ogden': {
        'abaqus_standard': {
            'compressible': abaqus_standard.psi_ogden_compressible,
            'incompressible': abaqus_standard.psi_ogden_incompressible
        },
        'log_strain': {
            'compressible': log_strain.psi_ogden_compressible,
            'incompressible': log_strain.psi_ogden_incompressible
        }
    },
    'yeoh': {
        'abaqus_standard': {
            'compressible': abaqus_standard.psi_yeoh_compressible,
            'incompressible': abaqus_standard.psi_yeoh_incompressible
        },
        'log_strain': {
            'compressible': log_strain.psi_yeoh_compressible,
            'incompressible': log_strain.psi_yeoh_incompressible
        }
    }
}

def get_hyperelastic_psi(model_name: str, is_incompressible: bool = False, formulation: str = 'abaqus_standard'):
    """
    Registry for hyperelastic material models.
    
    Args:
        model_name: Name of the model (e.g., 'neohookean', 'ogden', 'yeoh')
        is_incompressible: Whether to use the nearly-incompressible variant
        formulation: Which strain energy formulation to use ('abaqus_standard' or 'log_strain')
    """
    model_key = model_name.lower()
    if model_key not in MATERIAL_MODELS:
        raise ValueError(f"Unknown hyperelastic model: {model_name}")
    
    # Get formulation sub-registry
    f_reg = MATERIAL_MODELS[model_key].get(formulation)
    if f_reg is None:
        f_reg = MATERIAL_MODELS[model_key]['abaqus_standard']
        
    variant = 'incompressible' if is_incompressible else 'compressible'
    return f_reg[variant]
