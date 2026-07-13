import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optimistix as optx
from typing import Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

from .config import SolidMaterialConfig, SolverConfig
from hytom.material.constitutive import ConstitutiveLaws

@dataclass
class SolverResult:
    """Standardized solver output."""
    value: jnp.ndarray
    stats: dict = field(default_factory=dict)
    result: int = 0

class SolidHyperelasticSolver:
    """
    Equilibrium solver using traditional Ogden hyperelasticity + L-BFGS or Newton-CG.
    """
    def __init__(self, fea_model: Any, mat_config: SolidMaterialConfig, solve_config: SolverConfig, fixed_dofs: jnp.ndarray):
        self.fea = fea_model
        self.mat_cfg = mat_config
        self.solve_cfg = solve_config
        self.fixed_dofs = fixed_dofs
        
        # Sharding Setup (Multi-GPU)
        self.num_devices = jax.local_device_count()
        if self.num_devices > 1:
            print(f"  [SolidSolver] Detected {self.num_devices} GPUs. Initializing Named Sharding...")
            self.mesh = Mesh(jax.local_devices(), axis_names=('device',))
            self.sharding = NamedSharding(self.mesh, P('device'))
            
            self.sharded_conn = jax.device_put(self.fea.conn, self.sharding)
            self.sharded_dN = jax.device_put(self.fea.dN_dX_elems, self.sharding)
            self.sharded_detJ = jax.device_put(self.fea.detJ_elems, self.sharding)
        
        self._jit_solve = jit(type(self)._solve_logic, static_argnums=(0, 7, 9, 10))
        self._jit_full_state = jit(type(self)._compute_full_state_logic, static_argnums=(0, 6))

    @staticmethod
    def _element_energy(u_elem, rho_val, dN_dX, detJ, mus, alphas, K, is_inc, penalty=3.0, barrier_beta=1.0, barrier_weight=100.0):
        rho_fac = 1e-3 + rho_val**penalty
        def gauss_pt(dn_dx, det_j):
            F = jnp.eye(3) + u_elem.T @ dn_dx
            J = jnp.linalg.det(F)
            barrier = jnp.where(J < 0.1, 0.5 * barrier_beta * (0.1 - J)**2 / (J*J + 1e-6), 0.0)
            psi = ConstitutiveLaws.ogden(F, mus, alphas, kapp=K, is_incompressible=is_inc)
            # Use soft-clip to keep gradients active even for very high energies
            psi = jnp.nan_to_num(psi, nan=1e6, posinf=1e6, neginf=0.0)
            return (psi + barrier_weight * barrier) * det_j * rho_fac
        return jnp.sum(vmap(gauss_pt)(dN_dX, detJ))

    def _energy_objective(self, u_flat, rho_phys_in, f_load, mus, alphas, K, is_inc, penalty, bc_type="FORCE", barrier_weight=100.0):
        if bc_type == "DISPLACEMENT":
            # In displacement control, we minimize strain energy directly.
            u_full = u_flat * self.fixed_dofs + f_load * (1.0 - self.fixed_dofs)
            work_done = 0.0 
        elif bc_type == "FORCE":
            u_full = u_flat * self.fixed_dofs
            work_done = jnp.dot(f_load, u_full)
        else:
            # RAW / UNCONSTRAINED: Used for force assembly and diagnostics
            u_full = u_flat
            work_done = 0.0
        
        if self.num_devices > 1:
            rho_phys = jax.lax.with_sharding_constraint(rho_phys_in, self.sharding)
            conn = self.sharded_conn
            dN = self.sharded_dN
            detJ = self.sharded_detJ
        else:
            rho_phys = rho_phys_in
            conn = self.fea.conn
            dN = self.fea.dN_dX_elems
            detJ = self.fea.detJ_elems
            
        u_elems = u_full.reshape(-1, 3)[conn]
        
        # Numerical Integration: Weight by detJ and SIMP penalty
        rho_fac = self._compute_penalty_factor(rho_phys, penalty)
            
        def evaluate_batch(u_c, rho_c, dN_c, detJ_c):
            return vmap(
                lambda u, r, dN, dJ: self._element_energy(u, r, dN, dJ, mus, alphas, K, is_inc, penalty, self.solve_cfg.barrier_beta, barrier_weight)
            )(u_c, rho_c, dN_c, detJ_c)
            
        energies = evaluate_batch(u_elems, rho_phys, dN, detJ)
        return jnp.sum(energies) - work_done

    @staticmethod
    def _compute_penalty_factor(rho, penalty):
        """Standardized SIMP penalty factor."""
        return 1e-3 + rho**penalty

    def compute_energy(self, rho_phys, u_sol, f_ext, penalty):
        """User-facing entry point for energy calculation (differentiable)."""
        f_norm_in = jnp.linalg.norm(f_ext)
        adaptive_bw = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm_in * 5.0)
        
        return self._energy_objective(u_sol, rho_phys, f_ext, self.mat_cfg.mus, self.mat_cfg.alphas, self.mat_cfg.K, self.mat_cfg.is_incompressible, penalty, bc_type=self.solve_cfg.bc_type, barrier_weight=adaptive_bw)

    def _solve_logic(self, u_guess, rho_phys, f_ext, mus, alphas, K, is_inc, penalty, max_iter=None, tol=None):
        if self.num_devices > 1:
            rho_p = jax.lax.with_sharding_constraint(rho_phys, self.sharding)
        else:
            rho_p = rho_phys

        m_iter = max_iter if max_iter is not None else self.solve_cfg.max_iter
        m_tol = tol if tol is not None else self.solve_cfg.tol

        # Scaling factor: Use a physical Force-based scale
        is_disp = (self.solve_cfg.bc_type == "DISPLACEMENT")
        if is_disp:
            # 1. Compute Initial Internal Forces to use as normalization scale
            def unmasked_energy_fn(u_in):
                return self._energy_objective(u_in, rho_p, jnp.zeros_like(u_in), mus, alphas, K, is_inc, penalty, bc_type="RAW")
            
            f_int_initial = grad(unmasked_energy_fn)(u_guess)
            f_norm = jnp.linalg.norm(f_int_initial * self.fixed_dofs)
            f_norm = jnp.maximum(1.0, f_norm)
        else:
            f_norm = jnp.linalg.norm(f_ext) + 1e-8

        # Adaptive Barrier Weight: Scale with Load to prevent inversion at high forces
        adaptive_barrier = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm * 5.0)
        
        def objective_norm(u, args):
            r, f, m, a, k, pi, p, b_type, bw = args
            return self._energy_objective(u, r, f, m, a, k, pi, p, bc_type=b_type, barrier_weight=bw) / f_norm

        input_args = (rho_p, f_ext, mus, alphas, K, is_inc, penalty, self.solve_cfg.bc_type, adaptive_barrier)

        if self.solve_cfg.solver_type == "NEWTON_CG":
            # Matrix-Free Newton-CG with Backtracking Line Search
            def cond_fn(state):
                u, it, g_norm, _ = state
                return (it < self.solve_cfg.newton_max_iter) & (g_norm > m_tol)

            def body_fn(state):
                u, it, g_norm, step_size = state
                
                g_fn = lambda x: grad(objective_norm)(x, input_args)
                g = g_fn(u)
                
                def hvp(v):
                    return jax.jvp(g_fn, (u,), (v,))[1] + 1e-4 * v
                
                du, _ = jax.scipy.sparse.linalg.cg(
                    hvp, -g, 
                    tol=self.solve_cfg.cg_tol, 
                    maxiter=self.solve_cfg.cg_max_iter
                )
                
                def backtracking(alpha):
                    phi0 = objective_norm(u, input_args)
                    phi_prime0 = jnp.dot(g, du)
                    
                    def ls_cond(a):
                        phi_a = objective_norm(u + a * du, input_args)
                        return (phi_a > phi0 + 1e-4 * a * phi_prime0) & (a > 1e-6)
                    
                    def ls_body(a):
                        return a * 0.5
                    
                    return jax.lax.while_loop(ls_cond, ls_body, alpha)

                alpha_opt = backtracking(1.0)
                u_next = u + alpha_opt * du
                g_next = g_fn(u_next)
                
                return u_next, it + 1, jnp.linalg.norm(g_next), alpha_opt

            g0 = grad(objective_norm)(u_guess, input_args)
            u_final, its, gn, final_alpha = jax.lax.while_loop(
                cond_fn, body_fn, (u_guess, 0, jnp.linalg.norm(g0), 1.0)
            )
            sol = SolverResult(value=u_final, stats={'num_steps': its, 'final_alpha': final_alpha}, result=0)
        else:
            solver = optx.LBFGS(
                rtol=m_tol,
                atol=m_tol,
                history_length=self.solve_cfg.history_size
            )

            sol_raw = optx.minimise(
                objective_norm,
                solver,
                u_guess,
                args=input_args,
                max_steps=m_iter,
                throw=False
            )
            sol = SolverResult(value=sol_raw.value, stats=sol_raw.stats, result=sol_raw.result)

        u_final = sol.value * self.fixed_dofs
        if self.solve_cfg.bc_type == "DISPLACEMENT":
            u_final = u_final + f_ext * (1.0 - self.fixed_dofs)

        final_grad = grad(objective_norm)(sol.value, input_args)
        masked_grad = final_grad * self.fixed_dofs
        grad_norm = jnp.linalg.norm(masked_grad)
        max_grad = jnp.linalg.norm(masked_grad, ord=jnp.inf)
        rel_error = grad_norm / f_norm

        full_stats = {
            **sol.stats, 
            'error': grad_norm, 
            'max_error': max_grad, 
            'rel_error': rel_error,
            'result': sol.result
        }
        return u_final, full_stats
    
    def solve(self, rho_phys: jax.Array, u_guess: jax.Array, f_ext: jax.Array, penalty: float = 3.0, max_iter=None, tol=None):
        # Inject prescribed displacements into the initial guess for stability
        if self.solve_cfg.bc_type == "DISPLACEMENT":
            u_guess = u_guess * self.fixed_dofs + f_ext * (1.0 - self.fixed_dofs)
            
        return self._jit_solve(self, u_guess, rho_phys, f_ext, self.mat_cfg.mus, self.mat_cfg.alphas, self.mat_cfg.K, self.mat_cfg.is_incompressible, penalty, max_iter, tol)

    def compute_full_state(self, rho_phys: jax.Array, u_sol: jax.Array, penalty: float = 3.0, f_ext: Optional[jax.Array] = None) -> Dict[str, jax.Array]:
        """User-facing entry point for JITed full state calculation."""
        f_val = f_ext if f_ext is not None else jnp.zeros_like(u_sol)
        return self._jit_full_state(self, rho_phys, u_sol, self.mat_cfg.mus, self.mat_cfg.alphas, self.mat_cfg.K, self.mat_cfg.is_incompressible, penalty, f_val)

    def _compute_full_state_logic(self, rho_phys: jax.Array, u_sol: jax.Array, mus: Any, alphas: Any, K: float, is_inc: bool, penalty: float = 3.0, f_ext: jax.Array = None) -> Dict[str, jax.Array]:
        """JITable core logic for stress/strain retrieval."""
        u_elems = u_sol.reshape(-1, 3)[self.fea.conn]
        rho_facs = 1e-3 + rho_phys**penalty
        
        # Determine current barrier weight
        f_norm_in = jnp.linalg.norm(f_ext) if f_ext is not None else 1.0
        adaptive_bw = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm_in * 5.0)

        def elem_physics(u_e, rho, dn_dx_stack, rho_fac):
            dn_avg = jnp.mean(dn_dx_stack, axis=0) # Integration over element
            F = jnp.eye(3) + u_e.T @ dn_avg
            C = F.T @ F
            E_gl = 0.5 * (C - jnp.eye(3))
            
            # --- Total Stress (with Barrier) ---
            def energy_total_f(F_in):
                J = jnp.linalg.det(F_in)
                barrier = jnp.where(J < 0.1, 0.5 * self.solve_cfg.barrier_beta * (0.1 - J)**2 / (J*J + 1e-6), 0.0)
                return ConstitutiveLaws.ogden(F_in, mus, alphas, kapp=K, is_incompressible=is_inc) + adaptive_bw * barrier
            
            # --- Material Stress (No Barrier) ---
            def energy_mat_f(F_in):
                return ConstitutiveLaws.ogden(F_in, mus, alphas, kapp=K, is_incompressible=is_inc)

            psi_total = energy_total_f(F) * rho_fac
            P_total = grad(energy_total_f)(F) * rho_fac
            P_mat = grad(energy_mat_f)(F) * rho_fac

            J = jnp.linalg.det(F)
            sigma_total = (1.0 / (J + 1e-9)) * (P_total @ F.T)
            sigma_mat = (1.0 / (J + 1e-9)) * (P_mat @ F.T)
            
            # Von Mises (Material only)
            s_dev = sigma_mat - (jnp.trace(sigma_mat)/3.0)*jnp.eye(3)
            vm_mat = jnp.sqrt(1.5 * jnp.sum(s_dev**2))
            
            return {
                "psi": psi_total,
                "von_mises": vm_mat,
                "green_lagrange": E_gl.flatten(),
                "stress": sigma_total.flatten(),
                "mat_stress": sigma_mat.flatten()
            }
            
        state = vmap(elem_physics)(u_elems, rho_phys, self.fea.dN_dX_elems, rho_facs)
        
        # Calculate Global Reaction Forces
        def internal_energy_unmasked(u):
            return self._energy_objective(u, rho_phys, jnp.zeros_like(u), mus, alphas, K, is_inc, penalty, bc_type="RAW", barrier_weight=adaptive_bw)

        g_forces = grad(internal_energy_unmasked)(u_sol)
        reaction_vec = g_forces * (1.0 - self.fixed_dofs)
        reaction_norm = jnp.linalg.norm(reaction_vec)

        return {
            **state, 
            "reaction_force": reaction_norm,
            "reaction_vector": reaction_vec.reshape(-1, 3)
        }
