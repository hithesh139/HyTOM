import os
import sys
import time
import jax.numpy as jnp
from typing import Optional, Callable, Tuple, List, Any
from .config import OptimizationConfig
from .fea import MathKernels
from .optimization import OCOptimizer, MMAOptimizer
from hytom.utils.io import IOUtils
from hytom.utils.logging import Logger
from hytom.utils.plotting import plot_optimization_history

class BaseTopologyApp:
    """
    Abstract Base class for Topology Optimization Applications.
    Handles the three-phase execution workflow, continuation, and diagnostics.
    """
    def __init__(self, 
                 solver: Any, 
                 filter_obj: Any,
                 opt_cfg: OptimizationConfig,
                 prob_cfg: Optional[Any] = None,
                 output_dir: str = "RESULTS"):
        self.solver = solver
        self.filter = filter_obj
        self.cfg = opt_cfg
        self.prob_cfg = prob_cfg
        self.out_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.u_global = jnp.zeros(solver.fea.nodes.shape[0]*3)
        self.logger = Logger(os.path.join(output_dir, "optimization.log"))
        sys.stdout = self.logger
        sys.stderr = self.logger
        self.obj_history = []

        # Initialize Optimizer
        if self.cfg.optimizer_type.upper() == "MMA":
            self.optimizer = MMAOptimizer(self.cfg, self.filter)
        else:
            self.optimizer = OCOptimizer(self.cfg, self.filter)

    def _extract_stats(self, stats) -> Tuple[int, float, float, str]:
        """Handled robust extraction of solver statistics."""
        try:
            if isinstance(stats, dict):
                it = int(stats.get('num_steps', 0))
                abs_err = float(stats.get('max_error', stats.get('error', 0.0)))
                rel_err = float(stats.get('rel_error', 0.0))
                res = stats.get('result', 'UNKNOWN')
                if hasattr(res, 'name'): res_str = str(res.name)
                else: res_str = str(res).split('.')[-1].replace('>', '')
            else:
                it = int(getattr(stats, 'num_steps', 0))
                abs_err = float(getattr(stats, 'max_error', getattr(stats, 'error', 0.0)))
                rel_err = float(getattr(stats, 'rel_error', 0.0))
                res = getattr(stats, 'result', 'UNKNOWN')
                if hasattr(res, 'name'): res_str = str(res.name)
                else: res_str = str(res).split('.')[-1].replace('>', '')
            return it, abs_err, rel_err, res_str
        except Exception:
            return 0, 0.0, 0.0, "ERROR"

    def run(self, f_ext_full: jnp.ndarray, load_func: Optional[Callable[[float], jnp.ndarray]] = None) -> jnp.ndarray:
        """Executes the three-phase multiscale design workflow."""
        t_start_total = time.time()
        
        print("\n" + "="*50)
        print(f"=== {self.__class__.__name__.upper()} OPTIMIZATION ===")
        print("="*50)
        
        print("\n[OPTIMIZATION]")
        print(f"  Target Vol:   {self.cfg.target_vol}")
        print(f"  Penalty:      {self.cfg.penalty}")
        print(f"  Beta Init:    {self.cfg.beta_init}")
        
        if self.prob_cfg:
            print("\n[PROBLEM]")
            print(f"  Name:     {self.prob_cfg.name}")
            print(f"  Grid:     {self.prob_cfg.nx}x{self.prob_cfg.ny}x{self.prob_cfg.nz}")
        
        # Resume logic
        ckpt = IOUtils.load_checkpoint(self.out_dir)
        if ckpt is not None:
            start_step_opt = int(ckpt['step']) + 1
            rho_des_start = ckpt['rho_des']
            self.u_global = ckpt['u_global']
            if 'obj_history' in ckpt:
                self.obj_history = ckpt['obj_history'].tolist()
            print(f"\n[Resume] Found checkpoint. Resuming from Load Step {start_step_opt}...")
        else:
            # Phase 1: BASELINE
            print("\n=== PHASE 1: BASELINE ===")
            rho_baseline = self._get_baseline_rho()
            n_steps_1 = self.cfg.n_load_steps_baseline
            n_steps_2 = self.cfg.n_load_steps_opt
            
            if getattr(self.cfg, 'baseline_target_factor', None) is not None:
                target_baseline_factor = self.cfg.baseline_target_factor
            else:
                target_baseline_factor = 1.0 / n_steps_2 if n_steps_2 > 0 else 1.0
            
            vtu_1, times_1 = [], []
            
            for step in range(1, n_steps_1 + 1):
                t_step_start = time.time()
                factor = (step / n_steps_1) * target_baseline_factor
                f_step = load_func(factor) if load_func else f_ext_full * factor
                
                self.u_global, stats = self.solver.solve(rho_baseline, self.u_global, f_step, 
                                                         max_iter=self.solver.solve_cfg.baseline_max_iter,
                                                         tol=self.solver.solve_cfg.baseline_tol)
                
                it, abs_e, rel_e, res = self._extract_stats(stats)
                print(f"  [Baseline] Step {step}/{n_steps_1} | Factor {factor:.3f} | Solver: {res} ({it}) | RelErr: {rel_e:.2e} | Time: {time.time()-t_step_start:.1f}s")
                
                if self.cfg.save_vtu:
                    fname = os.path.join(self.out_dir, f"baseline_step_{step:02d}.vtu")
                    self._save_vtu(fname, rho_baseline, self.u_global, f_step)
                    vtu_1.append(fname); times_1.append(float(factor))
            
            if self.cfg.save_vtu: IOUtils.write_pvd(self.out_dir, "baseline", vtu_1, times_1)
            rho_des_start = self._get_initial_rho()
            start_step_opt = 1
        
        # Phase 2: OPTIMIZATION
        print("\n=== PHASE 2: OPTIMIZATION ===")
        rho_des = rho_des_start
        n_steps_2 = self.cfg.n_load_steps_opt
        all_opt_vtu, all_opt_times = [], []

        # Initialize beta to avoid UnboundLocalError if loop is skipped
        is_bin = self._is_binary()
        beta = self.cfg.beta_max if (is_bin and start_step_opt > n_steps_2) else self.cfg.beta_init

        for step in range(start_step_opt, n_steps_2 + 1):
            factor = step / n_steps_2
            f_step = load_func(factor) if load_func else f_ext_full * factor
            
            # Beta & Penalty Continuation logic
            is_bin = self._is_binary()
            beta = self.cfg.beta_init * (2.0 ** ((step - 1) // 2)) if is_bin else self.cfg.beta_init
            beta = min(beta, self.cfg.beta_max)
            
            # Allow penalty continuation if explicitly requested (penalty_init != penalty) or if binary
            if is_bin or (self.cfg.penalty_init != self.cfg.penalty):
                p_curr = self.cfg.penalty_init + (self.cfg.penalty - self.cfg.penalty_init) * (step - 1) / (n_steps_2 - 1) if n_steps_2 > 1 else self.cfg.penalty
            else:
                p_curr = 1.0 # Default for graded is physical (p=1)

            print(f"\n  [Opt] Load Step {step}/{n_steps_2} | Factor {factor:.2f} | Beta {beta:.2f} | Penalty {p_curr:.2f}")
            
            rho_des, u_sol, inner_files, inner_times, inner_objs, pe = self.optimizer.optimize(
                rho_des, f_step, beta, p_curr, step, self._optimization_step, self._get_phys
            )
            self.u_global = u_sol
            self.obj_history.extend(inner_objs)
            
            if self.cfg.save_vtu:
                IOUtils.write_pvd(self.out_dir, f"opt_step_{step:02d}", inner_files, inner_times)
                all_opt_vtu.extend(inner_files)
                all_opt_times.extend([float(step - 1) + t for t in inner_times])

            # Save Checkpoint
            IOUtils.save_checkpoint(self.out_dir, {
                'step': step,
                'rho_des': rho_des,
                'u_global': self.u_global,
                'obj_history': jnp.array(self.obj_history)
            })

        if self.cfg.save_vtu and all_opt_vtu:
            IOUtils.write_pvd(self.out_dir, "full_optimization", all_opt_vtu, all_opt_times)
        
        # Phase 3: VERIFICATION
        print("\n=== PHASE 3: VERIFICATION ===")
        rho_final = self._get_phys(rho_des, beta)
        n_steps_3 = self.cfg.n_load_steps_verify
        vtu_3, times_3 = [], []
        
        for step in range(1, n_steps_3 + 1):
            t_step_start = time.time()
            factor = step / n_steps_3
            f_step = load_func(factor) if load_func else f_ext_full * factor
            self.u_global, stats = self.solver.solve(rho_final, self.u_global, f_step, 
                                                     penalty=self.cfg.penalty,
                                                     max_iter=self.solver.solve_cfg.verify_max_iter,
                                                     tol=self.solver.solve_cfg.verify_tol)
            
            it, abs_e, rel_e, res = self._extract_stats(stats)
            print(f"  [Verify] Step {step}/{n_steps_3} | Factor {factor:.2f} | Solver: {res} ({it}) | RelErr: {rel_e:.2e} | Time: {time.time()-t_step_start:.1f}s")
            
            if self.cfg.save_vtu:
                fname = os.path.join(self.out_dir, f"verify_step_{step:02d}.vtu")
                self._save_vtu(fname, rho_final, self.u_global, f_step)
                vtu_3.append(fname); times_3.append(float(factor))
                
        if self.cfg.save_vtu: IOUtils.write_pvd(self.out_dir, "verification", vtu_3, times_3)
        
        self.publish_plots()
        self._post_process(rho_des)
        
        print(f"\n{self.__class__.__name__} Pipeline completed in {time.time() - t_start_total:.2f}s")
        return rho_des

    def _optimization_step(self, rho_des, f_step, beta, penalty, it, step):
        """Unified optimization step called by the optimizer."""
        rho_p = self._get_phys(rho_des, beta)
        t_start_solve = time.time()
        u_new, stats = self.solver.solve(rho_p, self.u_global, f_step, penalty=penalty,
                                         max_iter=self.solver.solve_cfg.opt_max_iter,
                                         tol=self.solver.solve_cfg.opt_tol)
        solve_time = time.time() - t_start_solve
        
        # Divergence checks
        it_sv, abs_e, rel_e, res_str = self._extract_stats(stats)
        max_u = float(jnp.max(jnp.abs(u_new)))
        is_failing = res_str in ["FAILURE", "DIVERGENCE", "ERROR", "NONCONVERGENT"]
        is_max_steps = (res_str == "MAX_STEPS_REACHED")
        is_acceptable = (not is_failing) and (not is_max_steps or rel_e < 1e-3)
        
        prev_max_u = float(jnp.max(jnp.abs(self.u_global)))
        u_jump = (max_u / (prev_max_u + 1e-6)) if prev_max_u > 1e-3 else 0.0
        is_collapsing = (u_jump > 10.0) or (max_u > 1e6)
        is_unstable = jnp.isnan(abs_e) or jnp.isnan(max_u)
        
        if (not is_acceptable) or is_collapsing or is_unstable:
            self._handle_divergence(step, it, res_str, abs_e, max_u, u_jump, u_new, rho_p, f_step)

        self.u_global = u_new
        
        # Calculate Objective and Sensitivities via AutoDiff
        obj_val, grad_rho = self._calculate_objective_and_grad(rho_des, f_step, beta, penalty)
        
        # Proper Force reporting
        f_norm_reported = self._get_force_norm(u_new, f_step)
        
        fname = ""
        if self.cfg.save_vtu:
            it_str = f"{it:03d}" if isinstance(it, int) else str(it)
            fname = os.path.join(self.out_dir, f"opt_step_{step:02d}_it_{it_str}.vtu")
            self._save_vtu(fname, rho_p, u_new, f_step)
            
        return u_new, float(obj_val), grad_rho, rho_p, fname, f_norm_reported, rel_e, it_sv, solve_time, abs_e

    def _handle_divergence(self, step, it, res_str, abs_e, max_u, u_jump, u_new, rho_p, f_step):
        print(f"\n" + "!"*60)
        print(f"[CRITICAL DIVERGENCE] Step {step}, Iteration {it}")
        print(f"  Solver Status:  {res_str}")
        print(f"  Residual Error: {abs_e:.2e}")
        print(f"  Max Disp [U]:  {max_u:.2e} (Jump: {u_jump:.2f}x)")
        print("!"*60)
        
        if self.cfg.save_vtu:
            fail_name = os.path.join(self.out_dir, f"FAILED_step_{step:02d}_it_{it}.vtu")
            self._save_vtu(fail_name, rho_p, u_new, f_step)
            print(f"  [Info] Saved diagnostic mesh to {fail_name}")
        
        self.publish_plots()
        raise RuntimeError(f"Optimization divergent at Step {step}, It {it}.")

    def _get_phys(self, rho_coarse, beta):
        r = self.filter.apply(rho_coarse)
        rho_proj = MathKernels.heaviside_proj(r, beta, eta=self.cfg.projection_eta)
        return self._map_to_fine(rho_proj)

    def publish_plots(self):
        if not self.obj_history: return
        plot_path = os.path.join(self.out_dir, "optimization_history.png")
        plot_optimization_history(self.obj_history, plot_path)

    # --- Abstract/Overridable Methods ---
    def _is_binary(self) -> bool:
        return self.cfg.design_type == "BINARY"

    def _get_baseline_rho(self) -> jnp.ndarray:
        return jnp.ones(self.solver.fea.n_elems)

    def _get_initial_rho(self) -> jnp.ndarray:
        raise NotImplementedError

    def _map_to_fine(self, rho_coarse) -> jnp.ndarray:
        return rho_coarse # Default: Identity (SolidApp)

    def _save_vtu(self, fname, rho, u, f_ext):
        IOUtils.save_vtu(fname, self.solver.fea.nodes, self.solver.fea.conn, u, rho, self.solver)

    def _calculate_objective_and_grad(self, rho_des, f_step, beta, penalty):
        """Must be implemented by subclasses to use AutoDiff."""
        raise NotImplementedError

    def _get_force_norm(self, u, f_ext):
        return float(jnp.linalg.norm(f_ext))

    def _post_process(self, rho_des):
        pass
