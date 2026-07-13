# Material Property Presets (Unified for Microscale & Macroscale)

# Standard Neo-Hookean Presets
NEOHOOKEAN_DEFAULT = {
    'E': 2000.0, 
    'nu': 0.33,
    'is_incompressible': False,
    'description': 'Standard Neo-Hookean preset'
}

NEOHOOKEAN_RUBBER_MEDIUM = {
    'E': 10e6, 
    'nu': 0.40,
    'is_incompressible': False,
    'description': 'Medium stiffness Rubber-like material'
}

NEOHOOKEAN_RUBBER_SOFT = {
    'E': 1e6,
    'nu': 0.48,
    'is_incompressible': False,
    'description': 'Soft Rubber-like material'
}

# Standard Ogden Presets
OGDEN_DEFAULT = {
    'mu1': 2.0e-5, 
    'alpha1': 27.0,
    'mu2': 0.82,    
    'alpha2': 6.7,
    'K': 100.0,
    'is_incompressible': False,
}

# Standard Yeoh Presets
YEOH_DEFAULT = {
    'c1': 0.5,
    'c2': 0.0,
    'c3': 0.0,
    'K': 1000.0,
    'is_incompressible': False,
}
