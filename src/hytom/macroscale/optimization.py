import jax
import jax.numpy as jnp
import numpy as np
import nlopt
import time
from functools import partial
from jax import jit
from abc import ABC, abstractmethod
from typing import Callable, Tuple, List, Union, Optional

from .fea import MathKernels

class OptimizationKernels:
    """
    JIT-compiled Optimization routines facilitating density updates.
    
    Provides specialized element-level iterative algorithms like the Optimality 
    Criteria (OC) method which relies heavily on compiled functional looping internally.
    """
    
    @partial(jit, static_argnums=(3,))
    def oc_update(rho: jnp.ndarray, sens: jnp.ndarray, target_vol: float, 
                  filter_fn: Optional[Callable] = None, beta: float = 1.0, eta: float = 0.5,
                  move_limit: float = 0.05, damping: float = 0.3, 
                  rho_min: float = 0.0, rho_max: float = 1.0, counts: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        Executes an Optimality Criteria Update utilizing a Bisection method.
        Updated to enforce volume constraint on the PHYSICAL density field.
        """
        B = jnp.maximum(-sens, 1e-10) 
        
        l1 = 0.0
        l2 = jnp.max(B) * 1e8 + 1.0 # Increased range for Lagrange multiplier
        
        def bisect_step(i, state):
            l1, l2 = state
            l_mid = 0.5 * (l1 + l2)
            
            term = (B / l_mid)**damping
            rho_can = rho * term
            
            rho_can = jnp.clip(rho_can, jnp.maximum(rho_min, rho - move_limit), jnp.minimum(rho_max, rho + move_limit))
            rho_can = jnp.clip(rho_can, rho_min, rho_max)
            
            # Map candidate to physical volume for constraint evaluation
            if filter_fn is not None:
                rho_p_coarse = MathKernels.heaviside_proj(filter_fn(rho_can), beta, eta)
            else:
                rho_p_coarse = MathKernels.heaviside_proj(rho_can, beta, eta)
                
            if counts is not None:
                # Weighted mean for multiscale volume consistency
                vol = jnp.sum(rho_p_coarse * counts) / jnp.sum(counts)
            else:
                vol = jnp.mean(rho_p_coarse)
            
            l1_new = jnp.where(vol > target_vol, l_mid, l1)
            l2_new = jnp.where(vol > target_vol, l2, l_mid)
            return l1_new, l2_new
            
        l1, l2 = jax.lax.fori_loop(0, 50, bisect_step, (l1, l2))
        
        l_mid = 0.5 * (l1 + l2)
        term = (B / l_mid)**damping
        rho_new = rho * term
        rho_new = jnp.clip(rho_new, jnp.maximum(rho_min, rho - move_limit), jnp.minimum(rho_max, rho + move_limit))
        rho_new = jnp.clip(rho_new, rho_min, rho_max)
        
        return rho_new

class BaseOptimizer(ABC):
    """
    Abstract Base Class for Topology Optimizers.
    """
    def __init__(self, cfg, filter_obj):
        self.cfg = cfg
        self.filter = filter_obj

    @abstractmethod
    def optimize(self, 
                 rho_start: jnp.ndarray, 
                 f_target: jnp.ndarray, 
                 beta: float, 
                 penalty: float,
                 param_step: int, 
                 shared_opt_step_fn: Callable,
                 get_phys_fn: Callable) -> Tuple[jnp.ndarray, jnp.ndarray, List[str], List[float], List[float], float]:
        pass

    def get_phys(self, rho: jnp.ndarray, beta: float) -> jnp.ndarray:
        """Helper mapping layout variables to physical structural densities."""
        r = self.filter.apply(rho)
        return MathKernels.heaviside_proj(r, beta, eta=self.cfg.projection_eta)

class MMAOptimizer(BaseOptimizer):
    """
    Implementation of the Advanced Method of Moving Asymptotes (MMA) using NLopt.
    """
    def optimize(self, rho_start, f_target, beta, penalty, param_step, shared_opt_step_fn, get_phys_fn):
        it_count = [0]
        c0 = [1.0]
        inner_files, inner_times, inner_objs = [], [], []
        self.last_rho = jnp.copy(rho_start)
        last_rho = [self.last_rho] # For closure tracking

        def objective(x, grad_store):
            t_start_it = time.time()
            it_count[0] += 1
            rho_d = jnp.array(x)
            
            result = shared_opt_step_fn(rho_d, f_target, beta, penalty, it_count[0], param_step)
            u_star, obj_val, sens, rho_p, fname, f_norm, lbfgs_err, lbfgs_it = result[:8]
            
            # Initial normalization factor
            if it_count[0] == 1: 
                # Normalize such that the starting objective magnitude is 10.0
                c0[0] = jnp.clip(jnp.abs(float(obj_val)) / 10.0, 1e-10, 1e12)
            
            scaled_obj = obj_val / c0[0]
            
            if self.cfg.debug_mode:
                vol_curr = jnp.mean(rho_p)
                max_u = jnp.max(jnp.abs(u_star))
                d_rho = jnp.max(jnp.abs(rho_d - self.last_rho))
                self.last_rho = jnp.copy(rho_d)
                last_rho[0] = self.last_rho
                
                # Check for extended status returns
                solve_time = result[8] if len(result) > 8 else 0.0
                abs_err = result[9] if len(result) > 9 else 0.0
                
                grad_norm = jnp.linalg.norm(sens)
                print(f"[DEBUG][MMA {it_count[0]:02d}] Obj: {float(obj_val):.7e} | Force: {float(f_norm):.2e} | Solver It: {lbfgs_it} | Solver Err: {float(lbfgs_err):.2e} (Abs: {float(abs_err):.2e}) | Vol: {float(vol_curr):.4f} | Max U: {float(max_u):.2e} | dRho: {float(d_rho):.6f} | gNorm: {float(grad_norm):.2e} | Solve: {solve_time:.1f}s")
                
            inner_files.append(fname)
            inner_times.append(it_count[0] / self.cfg.max_iter_per_step)
            inner_objs.append(float(obj_val))
                
            if grad_store.size > 0:
                grad_store[:] = np.array(sens / c0[0])
            return float(scaled_obj)
            
        def constraint(x, grad_store):
            rho_d = jnp.array(x)
            rho_p = get_phys_fn(rho_d, beta)
            vol = jnp.mean(rho_p)
            
            if grad_store.size > 0:
                # Chain Rule: dV/dRho_d = dV/dRho_p * dRho_p/dRho_filt * dRho_filt/dRho_d
                # 1. dV/dRho_p = 1/N
                # 2. dRho_p/dRho_filt = HeavisideDeriv
                # 3. dRho_filt/dRho_d = Filter
                # For multiscale, dRho_p/dRho_filt includes the mapping!
                
                # Sensitivity on coarse projected grid
                rho_filt = self.filter.apply(rho_d)
                dProj_coarse = MathKernels.heaviside_deriv(rho_filt, beta, eta=self.cfg.projection_eta)
                
                # Filter is linear, so we can apply it to the projected sensitivities
                # If NeuralApp, the mapping is rho_p_fine = rho_p_coarse[elem_to_cell]
                # Then dV_fine / dRho_p_coarse_j = counts_j / N_fine
                
                if hasattr(get_phys_fn, "__self__") and hasattr(get_phys_fn.__self__, "mapper"):
                    mapper = get_phys_fn.__self__.mapper
                    counts = mapper.cell_volumes if hasattr(mapper, "cell_volumes") else jnp.ones(len(x))
                    n_fine = len(rho_p)
                    # Weighted gradient for multiscale volume
                    grad_coarse = (dProj_coarse * counts) / n_fine
                else:
                    grad_coarse = dProj_coarse / len(x)
                
                grad = np.array(self.filter.apply(grad_coarse))
                grad_store[:] = grad / self.cfg.target_vol
            return float((vol / self.cfg.target_vol) - 1.0)

        opt = nlopt.opt(nlopt.LD_MMA, len(rho_start))
        opt.set_lower_bounds(self.cfg.rho_min)
        opt.set_upper_bounds(self.cfg.rho_max)
        opt.set_min_objective(objective)
        opt.add_inequality_constraint(constraint, 1e-4)
        opt.set_maxeval(self.cfg.max_iter_per_step)
        opt.set_ftol_rel(self.cfg.opt_tol)
        opt.set_initial_step(self.cfg.move_limit)
        
        try:
            x_new = opt.optimize(np.array(rho_start))
        except nlopt.RoundoffLimited:
            x_new = rho_start
            
        rho_new = jnp.array(x_new)
        # Final evaluation
        result = shared_opt_step_fn(rho_new, f_target, beta, penalty, "final", param_step)
        u_final, pe_final = result[0], result[1]
        return rho_new, u_final, inner_files, inner_times, inner_objs, pe_final

class OCOptimizer(BaseOptimizer):
    """
    Standard Optimality Criteria (OC) Optimizer.
    """
    def optimize(self, rho_start, f_target, beta, penalty, param_step, shared_opt_step_fn, get_phys_fn):
        rho_d = rho_start
        inner_files, inner_times, inner_objs = [], [], []
        
        final_pe = 0.0
        u_star = None
        self.last_rho = rho_start
        for i in range(self.cfg.max_iter_per_step):
            t_start_it = time.time()
            result = shared_opt_step_fn(rho_d, f_target, beta, penalty, i+1, param_step)
            u_star, pe, sens, rho_p, fname, f_norm, lbfgs_err, lbfgs_it = result[:8]
            
            final_pe = pe
            
            # Map OC update to use the correct volume consistency
            # If application is multiscale, we pass the mapping info to the kernel
            counts = jnp.ones(len(rho_d))
            if hasattr(get_phys_fn, "__self__") and hasattr(get_phys_fn.__self__, "mapper"):
                mapper = get_phys_fn.__self__.mapper
                counts = mapper.cell_volumes if hasattr(mapper, "cell_volumes") else counts

            rho_d_new = OptimizationKernels.oc_update(
                rho_d, sens, self.cfg.target_vol, 
                filter_fn=self.filter.apply,
                beta=beta,
                eta=self.cfg.projection_eta,
                move_limit=self.cfg.move_limit, 
                damping=self.cfg.oc_damping,
                rho_min=self.cfg.rho_min,
                rho_max=self.cfg.rho_max,
                counts=counts
            )
            
            if self.cfg.debug_mode:
                vol = jnp.mean(get_phys_fn(rho_d_new, beta))
                max_u = jnp.max(jnp.abs(u_star))
                max_change = jnp.max(jnp.abs(rho_d_new - rho_d))
                
                # Check for extended status returns
                solve_time = result[8] if len(result) > 8 else 0.0
                abs_err = result[9] if len(result) > 9 else 0.0
                
                grad_norm = jnp.linalg.norm(sens)
                print(f"[DEBUG][OC {i+1:02d}] PE/Obj: {float(pe):.7e} | Force: {float(f_norm):.2e} | Solver It: {lbfgs_it} | Solver Err: {float(lbfgs_err):.2e} (Abs: {float(abs_err):.2e}) | Vol: {float(vol):.4f} | Max U: {float(max_u):.2e} | dRho: {float(max_change):.6f} | gNorm: {float(grad_norm):.2e} | Solve: {solve_time:.1f}s")
                
            self.last_rho = rho_d_new
            rho_d = rho_d_new
            inner_files.append(fname)
            inner_times.append((i+1) / self.cfg.max_iter_per_step)
            inner_objs.append(float(pe))
        
        result = shared_opt_step_fn(rho_d, f_target, beta, penalty, "final", param_step)
        u_final, pe_final = result[0], result[1]
        return rho_d, u_final, inner_files, inner_times, inner_objs, pe_final
