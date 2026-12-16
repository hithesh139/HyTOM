from dataclasses import dataclass
from typing import Dict, Any, Optional
import yaml
import os
import glob
import jax

@dataclass
class OptimizationConfig:
    """Core settings for the Topology Optimization loop."""
    target_vol: float = 0.5
    filter_radius: float = 2.0
    optimizer_type: str = "MMA" 
    design_type: str = "BINARY" # "BINARY" or "GRADED"
    
    n_load_steps: int = 5
    n_load_steps_baseline: Optional[int] = None
    n_load_steps_opt: Optional[int] = None
    n_load_steps_verify: Optional[int] = None

    max_iter_per_step: int = 15
    opt_tol: float = 1e-7
    move_limit: float = 0.05
    oc_damping: float = 0.3
    projection_eta: float = 0.5
    
    rho_min: float = 0.0
    rho_max: float = 1.0

    beta_init: float = 1.0
    beta_max: float = 16.0
    penalty: float = 3.0
    penalty_init: float = 1.0

    baseline_target_factor: Optional[float] = None
    debug_mode: bool = True
    save_vtu: bool = True

    def __post_init__(self):
        if self.n_load_steps_baseline is None: self.n_load_steps_baseline = 1
        if self.n_load_steps_opt is None: self.n_load_steps_opt = self.n_load_steps
        if self.n_load_steps_verify is None: self.n_load_steps_verify = self.n_load_steps * 2

@dataclass
class NeuralOptimizationConfig(OptimizationConfig):
    """Lattice-specific settings for Multiscale Topology Optimization."""
    lattice_pitch: float = 20.0 
    lattice_type: str = "GRADED"  # "GRADED" or "BINARY" design mode
    allow_removal: bool = True    
    
    # Synthesis (Phase 4)
    synthesis_lattice: str = "bcc"  # unit-cell topology used to tile the final design
    synthesis_res: int = 20
    synthesis_smooth: bool = True
    calibration_path: Optional[str] = None

@dataclass
class SolidOptimizationConfig(OptimizationConfig):
    """Standard settings for Single-scale Solid Topology Optimization."""
    pass

@dataclass
class SolverConfig:
    """Settings for the inner Equilibrium Solver."""
    max_iter: int = 5000
    tol: float = 1e-5
    atol: float = 1e-6
    
    baseline_max_iter: Optional[int] = None
    baseline_tol: Optional[float] = None
    baseline_atol: Optional[float] = None
    opt_max_iter: Optional[int] = None
    opt_tol: Optional[float] = None
    opt_atol: Optional[float] = None
    verify_max_iter: Optional[int] = None
    verify_tol: Optional[float] = None
    verify_atol: Optional[float] = None
    
    history_size: int = 100
    linesearch: str = "backtracking"
    verbose: bool = False
    bc_type: str = "FORCE"
    solver_type: str = "LBFGS" 
    barrier_beta: float = 1.0
    barrier_weight: float = 100.0

    # Newton-CG Specific
    newton_max_iter: int = 20
    cg_max_iter: int = 500
    cg_tol: float = 1e-3

    def __post_init__(self):
        if self.baseline_max_iter is None: self.baseline_max_iter = self.max_iter
        if self.baseline_tol is None: self.baseline_tol = self.tol
        if self.baseline_atol is None: self.baseline_atol = self.atol
        if self.opt_max_iter is None: self.opt_max_iter = self.max_iter
        if self.opt_tol is None: self.opt_tol = self.tol
        if self.opt_atol is None: self.opt_atol = self.atol
        if self.verify_max_iter is None: self.verify_max_iter = self.max_iter
        if self.verify_tol is None: self.verify_tol = self.tol
        if self.verify_atol is None: self.verify_atol = self.atol

@dataclass
class NeuralMaterialConfig:
    """Configuration for the Neural Surrogate Material Model."""
    nn_model_dir: str 

@dataclass
class SolidMaterialConfig:
    """Configuration for traditional Hyperelastic Material Models."""
    mus: jax.Array
    alphas: jax.Array
    K: float = 100.0
    is_incompressible: bool = False

# Problem loading logic
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
PROBLEMS_ROOT = os.path.abspath(os.path.join(CONFIG_DIR, "../../../problems"))

def load_problem_defaults() -> Dict[str, Any]:
    all_defaults = {}
    yaml_files = glob.glob(os.path.join(PROBLEMS_ROOT, "**/*.yaml"), recursive=True)
    for yf in yaml_files:
        try:
            with open(yf, 'r') as f:
                data = yaml.safe_load(f)
                if data: all_defaults.update(data)
        except Exception as e:
            print(f"  [Warning] Failed to load {yf}: {e}")
    return all_defaults

PROBLEM_DEFAULTS = load_problem_defaults()

@dataclass
class ProblemConfig:
    """Domain and output settings."""
    name: str = "MBB"
    type: str = "BENCHMARK"
    nx: int = 60
    ny: int = 10
    nz: int = 5
    lx: float = 600.0
    ly: float = 100.0
    lz: float = 100.0
    load_mag: float = -100.0
    load_disp: float = 0.0
    bending_y: float = 0.0
    twist_rad: float = 0.0
    bc_type: str = "FORCE"
    output_folder: str = "RESULTS/"

    @classmethod
    def load_from_registry(cls, name: str, **overrides) -> "ProblemConfig":
        if name not in PROBLEM_DEFAULTS:
            print(f"  [Warning] Problem '{name}' not found. Using fallback.")
            return cls(name=name, **overrides)
        params = PROBLEM_DEFAULTS[name].copy()
        import inspect
        valid_fields = {f.name for f in inspect.signature(cls).parameters.values()}
        filtered_params = {k: v for k, v in params.items() if k in valid_fields}
        filtered_params.update(overrides)
        filtered_params['name'] = name
        return cls(**filtered_params)
