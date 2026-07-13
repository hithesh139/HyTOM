import os
import jax
import jax.numpy as jnp
from typing import Optional, Callable, Tuple
from .base_app import BaseTopologyApp
from .config import SolidOptimizationConfig
from .filtering import DensityFilter
from .solid_solver import SolidHyperelasticSolver
from hytom.utils.io import IOUtils

class SolidApp(BaseTopologyApp):
    """
    Application Driver for Single-scale Solid Topology Optimization.
    Inherits from BaseTopologyApp and utilizes JAX AutoDiff for sensitivities.
    """
    
    def __init__(self, 
                 solver: SolidHyperelasticSolver, 
                 filter_obj: DensityFilter,
                 opt_cfg: SolidOptimizationConfig,
                 prob_cfg: Optional[any] = None,
                 output_dir: str = "RESULTS_SOLID"):
        super().__init__(solver, filter_obj, opt_cfg, prob_cfg, output_dir)

    def _get_baseline_rho(self) -> jnp.ndarray:
        return jnp.ones(self.solver.fea.n_elems)

    def _get_initial_rho(self) -> jnp.ndarray:
        # Start slightly above target volume to give optimizer headroom
        init_vol = jnp.minimum(0.9, self.cfg.target_vol + 0.1)
        return jnp.ones(self.solver.fea.n_elems) * init_vol

    def _save_vtu(self, fname, rho, u, f_ext):
        full_state = self.solver.compute_full_state(rho, u, f_ext=f_ext)
        IOUtils.save_vtu(fname, self.solver.fea.nodes, self.solver.fea.conn, u, rho, self.solver, state=full_state)

    def _calculate_objective_and_grad(self, rho_des, f_step, beta, penalty):
        """Uses JAX AutoDiff for exact single-scale sensitivities."""
        
        def energy_fn(rho_d):
            # Design -> Filtered -> Projected
            rho_filt = self.filter.apply(rho_d)
            from .fea import MathKernels
            rho_p = MathKernels.heaviside_proj(rho_filt, beta, eta=self.cfg.projection_eta)
            
            # Energy at equilibrium
            return self.solver.compute_energy(rho_p, self.u_global, f_step, penalty)

        val, grad_rho = jax.value_and_grad(energy_fn)(rho_des)
        
        # Normalize by domain volume to stabilize optimizer across scales
        vol_total = self.solver.fea.total_volume
        
        # Consistent Objective for stiffness maximization:
        # Both Force and Displacement control require minimizing the negative potential energy (-val).
        final_obj = -val / vol_total
        final_grad = -grad_rho / vol_total
        
        return final_obj, final_grad

    def _get_force_norm(self, u, f_ext):
        is_disp = (self.solver.solve_cfg.bc_type == "DISPLACEMENT")
        if is_disp:
            # We need to compute reaction force based on CURRENT physical density
            rho_val = self.optimizer.last_rho if hasattr(self.optimizer, "last_rho") else jnp.ones(self.solver.fea.n_elems)
            rho_phys = self._get_phys(rho_val, 1.0)
            full_state = self.solver.compute_full_state(rho_phys, u, f_ext=f_ext)
            return float(full_state['reaction_force'])
        return float(jnp.linalg.norm(f_ext))
