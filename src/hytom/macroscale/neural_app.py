import os
import jax
import jax.numpy as jnp
import numpy as np
from typing import Optional, Callable, Tuple
from .base_app import BaseTopologyApp
from .config import NeuralOptimizationConfig
from .mapping import LatticeMapper
from .filtering import DensityFilter
from .neural_solver import NeuralHyperelasticSolver
from hytom.utils.io import IOUtils

class NeuralApp(BaseTopologyApp):
    """
    Application Driver for Neural Multiscale Topology Optimization.
    Inherits from BaseTopologyApp and utilizes JAX AutoDiff for sensitivities.
    """
    
    def __init__(self, 
                 solver: NeuralHyperelasticSolver, 
                 mapper: LatticeMapper,
                 filter_obj: DensityFilter,
                 opt_cfg: NeuralOptimizationConfig,
                 prob_cfg: Optional[any] = None,
                 output_dir: str = "RESULTS_NEURAL"):
        super().__init__(solver, filter_obj, opt_cfg, prob_cfg, output_dir)
        self.mapper = mapper

    def _is_binary(self) -> bool:
        """Determines if the design should be pushed to 0/1."""
        return self.cfg.lattice_type.upper() == "BINARY"

    def _get_baseline_rho(self) -> jnp.ndarray:
        return jnp.ones(self.solver.fea.n_elems)

    def _get_initial_rho(self) -> jnp.ndarray:
        # Start slightly above target volume to give optimizer headroom
        init_vol = jnp.minimum(0.9, self.cfg.target_vol + 0.1)
        return jnp.ones(self.mapper.n_cells) * init_vol

    def _map_to_fine(self, rho_coarse) -> jnp.ndarray:
        return self.mapper.map_to_fine(rho_coarse)

    def _save_vtu(self, fname, rho_phys, u, f_ext):
        full_state = self.solver.compute_full_state(rho_phys, u, f_ext=f_ext)
        IOUtils.save_vtu(fname, self.solver.fea.nodes, self.solver.fea.conn, u, rho_phys, self.solver, state=full_state)

    def _calculate_objective_and_grad(self, rho_des, f_step, beta, penalty):
        """Uses JAX AutoDiff to compute exact sensitivities."""
        
        def energy_fn(rho_d):
            # Map Design -> Physical Fine scale
            rho_p_fine = self._get_phys(rho_d, beta)
            
            # 2. Compute Energy at equilibrium
            return self.solver.compute_energy(rho_p_fine, self.u_global, f_step, penalty)

        # Optimization: We use jax.value_and_grad
        val, grad_rho = jax.value_and_grad(energy_fn)(rho_des)
        
        # Consistent Objective for stiffness optimization:
        # Force Control: Minimize Compliance (Equivalent to Minimizing Potential Energy)
        # Displacement Control: Maximize Stiffness (Equivalent to Minimizing Negative Strain Energy)
        is_disp = (self.solver.solve_cfg.bc_type == "DISPLACEMENT")
        final_obj = -val if is_disp else val
        final_grad = -grad_rho if is_disp else grad_rho
        
        return final_obj, final_grad

    def _get_force_norm(self, u, f_ext):
        is_disp = (self.solve_cfg.bc_type == "DISPLACEMENT" if hasattr(self, "solve_cfg") else self.solver.solve_cfg.bc_type == "DISPLACEMENT")
        if is_disp:
            # We need to compute reaction force based on CURRENT physical density
            full_state = self.solver.compute_full_state(self._get_phys(self.optimizer.last_rho if hasattr(self.optimizer, "last_rho") else jnp.ones(self.mapper.n_cells)*self.cfg.target_vol, 1.0), u, f_ext=f_ext)
            return float(full_state['reaction_force'])
        return float(jnp.linalg.norm(f_ext))

    def _post_process(self, rho_des):
        print("\n=== PHASE 4: SYNTHESIS ===")
        
        # 1. Calculate Physical Densities and Centroids
        is_bin = self._is_binary()
        beta_final = self.cfg.beta_max if is_bin else 1.0
        
        print(f"  [Synthesis] Mapping design to physical field (beta={beta_final})...")
        rho_phys_fine = np.array(self._get_phys(rho_des, beta_final))
        
        print("  [Synthesis] Computing element centroids...")
        nodes = np.array(self.solver.fea.nodes)
        conn = np.array(self.solver.fea.conn)
        centroids = np.mean(nodes[conn], axis=1)
        
        lattice_ext = ".ply" if self.cfg.synthesis_smooth else ".vtu"
        lattice_out = os.path.join(self.out_dir, "optimized_lattice" + lattice_ext)
        
        try:
            from hytom.geometry.tiling import generate_graded_structure
            generate_graded_structure(
                pitch=self.cfg.lattice_pitch, 
                output_file=lattice_out, 
                resolution=self.cfg.synthesis_res,
                lattice_type=self.cfg.synthesis_lattice.lower(),
                smooth=self.cfg.synthesis_smooth,
                calibration_path=self.cfg.calibration_path,
                min_rho=self.cfg.rho_min,
                densities=rho_phys_fine,
                positions=centroids
            )
        except Exception as e:
            print(f"  [Warning] Synthesis failed: {e}")
            import traceback
            traceback.print_exc()
