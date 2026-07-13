import jax
import jax.numpy as jnp
from jax import jit, vmap, grad, lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optimistix as optx
from typing import Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

from hytom.neural.surrogate import SurrogateModel
from .config import NeuralMaterialConfig, SolverConfig

@dataclass
class SolverResult:
    """Standardized solver output to match Optimistix and custom solvers."""
    value: jnp.ndarray
    stats: dict = field(default_factory=dict)
    result: int = 0

class NeuralConstitutiveLaws:
    """
    Neural Surrogate Material Models.
    Computes Strain Energy Density (Psi) using the trained Neural Network.
    """
    
    @staticmethod
    def compute_zero_strain_corrections(
        rho_val: jax.Array, 
        nn_params: Any, 
        norm_stats: Dict[str, Any], 
        apply_fn: Any
    ) -> Tuple[jax.Array, jax.Array]:
        """
        Computes the 'Ghost' Energy and Stress at zero strain (E=0).
        """
        scale_E = norm_stats['E_scale']
        min_vf = norm_stats['vf_min']
        range_vf = norm_stats['vf_range']
        min_Psi = norm_stats['Psi_min']
        range_Psi = norm_stats['Psi_range']
        
        # Normalize Density
        vol_norm = (rho_val - min_vf) / range_vf
        vol_in = vol_norm.reshape(1, 1)
        
        def run_nn(E_in_local):
            return apply_fn({'params': nn_params}, E_in_local, vol_in)[0,0]

        # B) Value at Zero Strain (Ghost Energy Correction)
        E0_norm = jnp.zeros((1, 9))
        psi0_norm = run_nn(E0_norm)
        psi0_val = psi0_norm * range_Psi + min_Psi
        
        # C) Stress at Zero Strain (Ghost Force Correction)
        def nn_energy_wrt_E(E_tensor):
            # Norm
            e_norm = E_tensor / scale_E
            p_n = run_nn(e_norm.flatten()[None, ...])
            return p_n * range_Psi + min_Psi

        S0 = grad(nn_energy_wrt_E)(jnp.zeros((3,3)))
        return psi0_val, S0
    
    @staticmethod
    def psi_neural_energy(
        F: jax.Array, 
        rho_val: jax.Array, 
        nn_params: Any, 
        norm_stats: Dict[str, Any], 
        apply_fn: Any, 
        corrections: Optional[Tuple[jax.Array, jax.Array]] = None,
        barrier_beta: float = 1.0,
        barrier_weight: float = 100.0
    ) -> jax.Array:
        """
        Computes Strain Energy Density using the Neural Surrogate with corrections.
        Includes a J-Barrier to prevent element inversion.
        """
        # --- 1. J-Barrier Stability ---
        J = jnp.linalg.det(F)
        barrier = jnp.where(J < 0.1, 0.5 * barrier_beta * (0.1 - J)**2 / (J*J + 1e-6), 0.0) 
        
        # --- 2. Neural Energy ---
        C = F.T @ F
        E_green = 0.5 * (C - jnp.eye(3))
        
        scale_E = norm_stats['E_scale']
        min_vf = norm_stats['vf_min']
        range_vf = norm_stats['vf_range']
        min_Psi = norm_stats['Psi_min']
        range_Psi = norm_stats['Psi_range']
        
        # Normalize Inputs
        E_norm = E_green / scale_E
        vol_norm = (rho_val - min_vf) / range_vf
        
        # Reshape for NN
        vol_in = vol_norm.reshape(1, 1)
        e_norm_flat = E_norm.flatten().reshape(1, 9)
        
        # Helper to run NN
        def run_nn(E_in_local):
            return apply_fn({'params': nn_params}, E_in_local, vol_in)[0,0]

        # A) Value at Current Strain
        psi_norm = run_nn(e_norm_flat)
        psi_val = psi_norm * range_Psi + min_Psi
        
        # B/C) Corrections (Ghost Subtraction)
        if corrections is None:
            psi0_val, S0 = NeuralConstitutiveLaws.compute_zero_strain_corrections(rho_val, nn_params, norm_stats, apply_fn)
        else:
            psi0_val, S0 = corrections
        
        # Corrected Energy
        # Note: S0 * E_green enforces that stress is 0 at E=0
        psi_corrected = psi_val - psi0_val - jnp.sum(S0 * E_green)
        
        # Stability: Ensure Strain Energy is non-negative despite NN extrapolation errors
        psi_safe = jnp.maximum(1e-6, psi_corrected)
        
        # Add Barrier
        psi_total = psi_safe + barrier_weight * barrier
        return psi_total

class NeuralHyperelasticSolver:
    """
    Equilibrium solver using Neural Surrogate + L-BFGS or Newton-CG.
    Minimizes Total Potential Energy: E_total = Sum(Psi(u)) - Forces * u.
    """
    def __init__(self, fea_model: Any, mat_config: NeuralMaterialConfig, solve_config: SolverConfig, fixed_dofs: jnp.ndarray):
        self.fea = fea_model
        self.mat_cfg = mat_config
        self.solve_cfg = solve_config
        self.fixed_dofs = fixed_dofs # (N_nodes * 3,) mask
        
        # Sharding Setup (Multi-GPU)
        self.num_devices = jax.local_device_count()
        if self.num_devices > 1:
            print(f"  [NeuralSolver] Detected {self.num_devices} GPUs. Initializing Named Sharding...")
            self.mesh = Mesh(jax.local_devices(), axis_names=('device',))
            self.sharding = NamedSharding(self.mesh, P('device'))
            
            # Pre-shard mesh data
            self.sharded_conn = jax.device_put(self.fea.conn, self.sharding)
            self.sharded_dN = jax.device_put(self.fea.dN_dX_elems, self.sharding)
            self.sharded_detJ = jax.device_put(self.fea.detJ_elems, self.sharding)
        
        self._load_surrogate()
        self._jit_solve = jit(type(self)._solve_logic, static_argnums=(0, 7, 8))
        self._jit_full_state = jit(type(self)._compute_full_state_logic, static_argnums=(0,))

    def _load_surrogate(self):
        print(f"  [NeuralSolver] Loading Surrogate from {self.mat_cfg.nn_model_dir}...")
        surrogate = SurrogateModel()
        surrogate.load(self.mat_cfg.nn_model_dir)
        
        if surrogate.params is None:
            raise ValueError("Failed to load surrogate parameters.")
            
        self.nn_params = surrogate.params
        self.norm_stats = surrogate.norm_stats
        self.apply_fn = surrogate.model.apply
        print(f"  [NeuralSolver] Surrogate loaded successfully. Adaptive Barrier: Enabled (Base Weight: {self.solve_cfg.barrier_weight})")

    @staticmethod
    def _element_energy(u_elem, rho_val, dN_dX, detJ, corrections, nn_params, norm_stats, apply_fn, penalty=3.0, barrier_beta=1.0, barrier_weight=100.0):
        rho_fac = 1e-3 + rho_val**penalty
        def gauss_pt(dn_dx, det_j):
            F = jnp.eye(3) + u_elem.T @ dn_dx
            # Ensure det(F) is passed to the barrier indirectly via psi_neural_energy
            psi = NeuralConstitutiveLaws.psi_neural_energy(
                F, rho_val, nn_params, norm_stats, apply_fn, corrections, barrier_beta, barrier_weight
            )
            # Add a secondary hard guard against NaN for extremely collapsed elements
            psi = jnp.where(jnp.isnan(psi), 1e10, psi)
            return psi * det_j * rho_fac
        return jnp.sum(vmap(gauss_pt)(dN_dX, detJ))

    def _energy_objective(self, u_flat, rho_phys_in, f_load, corrections_all, nn_params, norm_stats, apply_fn, penalty, bc_type="FORCE", barrier_weight=100.0):
        if bc_type == "DISPLACEMENT":
            # In displacement control, we minimize strain energy directly.
            # prescribed_values (f_load) are at (1-fixed_dofs) locations.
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
        psi0_vals, S0_vals = corrections_all
        
        # --- Vectorized Integration ---
        # Current shapes: u_elems (E, 8, 3), dN (E, 8, 8, 3), detJ (E, 8)
        # F = I + u_nodes.T @ dN_dX
        F = jnp.eye(3)[None, None, ...] + jnp.einsum('enk,egnb->egkb', u_elems, dN)
        
        # Flatten all Gauss points across all elements for a single large NN batch
        # This is significantly faster in JAX than nested vmap calls.
        F_flat = F.reshape(-1, 3, 3)
        rho_rep = jnp.repeat(rho_phys, 8)
        p0_rep = jnp.repeat(psi0_vals, 8)
        s0_rep = jnp.repeat(S0_vals, 8, axis=0)
        
        psi_all = vmap(lambda F_in, r_in, p0_in, s0_in: NeuralConstitutiveLaws.psi_neural_energy(
            F_in, r_in, nn_params, norm_stats, apply_fn, (p0_in, s0_in), 
            self.solve_cfg.barrier_beta, barrier_weight
        ))(F_flat, rho_rep, p0_rep, s0_rep)
        
        # Guard against NaN/extreme values
        psi_all = jnp.where(jnp.isnan(psi_all), 1e10, psi_all)
        
        # Numerical Integration: Weight by detJ and SIMP penalty
        # Ensure we use the exact same penalty logic throughout
        rho_fac = self._compute_penalty_factor(rho_phys, penalty)
        rho_fac_rep = jnp.repeat(rho_fac, 8)
        
        detJ_flat = detJ.flatten()
        
        element_energies = (psi_all * detJ_flat * rho_fac_rep).reshape(-1, 8)
        return jnp.sum(element_energies) - work_done

    @staticmethod
    def _compute_penalty_factor(rho, penalty):
        """Standardized SIMP penalty factor."""
        return 1e-3 + rho**penalty

    def compute_energy(self, rho_phys, u_sol, f_ext, penalty):
        """User-facing entry point for energy calculation (differentiable)."""
        # We need corrections_all
        is_uniform = jnp.all(jnp.abs(rho_phys - rho_phys[0]) < 1e-6)
        def _get_single_correction(_):
            p0, s0 = NeuralConstitutiveLaws.compute_zero_strain_corrections(rho_phys[0], self.nn_params, self.norm_stats, self.apply_fn)
            return jnp.full((self.fea.n_elems,), p0), jnp.broadcast_to(s0[None, ...], (self.fea.n_elems, 3, 3))
        def _get_batch_correction(_):
            return vmap(lambda r: NeuralConstitutiveLaws.compute_zero_strain_corrections(r, self.nn_params, self.norm_stats, self.apply_fn))(rho_phys)
        corrections_all = jax.lax.cond(is_uniform, _get_single_correction, _get_batch_correction, None)
        
        f_norm_in = jnp.linalg.norm(f_ext)
        adaptive_bw = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm_in * 5.0)
        
        return self._energy_objective(u_sol, rho_phys, f_ext, corrections_all, self.nn_params, self.norm_stats, self.apply_fn, penalty, bc_type=self.solve_cfg.bc_type, barrier_weight=adaptive_bw)

    def _solve_logic(self, u_guess, rho_phys, f_ext, nn_params, norm_stats, penalty, max_iter=None, tol=None, atol=None):
        if self.num_devices > 1:
            rho_p = jax.lax.with_sharding_constraint(rho_phys, self.sharding)
        else:
            rho_p = rho_phys

        # Optimization: Avoid redundant NN gradient evaluations if density is uniform (e.g. Baseline)
        is_uniform = jnp.all(jnp.abs(rho_p - rho_p[0]) < 1e-6)
        
        def _get_single_correction(_):
            p0, s0 = NeuralConstitutiveLaws.compute_zero_strain_corrections(rho_p[0], nn_params, norm_stats, self.apply_fn)
            # Broadcast to match full mesh geometry
            p0_vals = jnp.full((self.fea.n_elems,), p0)
            s0_vals = jnp.broadcast_to(s0[None, ...], (self.fea.n_elems, 3, 3))
            return p0_vals, s0_vals
            
        def _get_batch_correction(_):
            return vmap(lambda r: NeuralConstitutiveLaws.compute_zero_strain_corrections(r, nn_params, norm_stats, self.apply_fn))(rho_p)
        
        # Use lax.cond to ensure only the necessary branch is executed during JIT
        corrections_all = jax.lax.cond(is_uniform, _get_single_correction, _get_batch_correction, None)
        
        m_iter = max_iter if max_iter is not None else self.solve_cfg.max_iter
        m_tol = tol if tol is not None else self.solve_cfg.tol
        m_atol = atol if atol is not None else self.solve_cfg.atol

        # Scaling factor: Use a physical Force-based scale
        is_disp = (self.solve_cfg.bc_type == "DISPLACEMENT")
        if is_disp:
            # In displacement control, f_norm should be independent of the INITIAL mismatch
            # to avoid masking errors when the guess is very poor.
            # We use a characteristic force based on the prescibed displacement and rho_p
            u_char = f_ext * (1.0 - self.fixed_dofs) # This is the target displacement at fixed nodes
            f_norm = jnp.linalg.norm(u_char) * (jnp.mean(rho_p)**penalty) * 1e3 + 1e-3
            f_norm = jnp.maximum(1.0, f_norm)
        else:
            f_norm = jnp.linalg.norm(f_ext) + 1e-8
        
        # Adaptive Barrier Weight: Scale with Load to prevent inversion at high forces
        # Increased scaling factor (1.0 -> 5.0) for better high-load stability
        adaptive_barrier = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm * 5.0)
        
        def objective_norm(u, args):
            r, f, corr, p, b_type, bw = args
            # Check for NaN displacement (divergence)
            u = jnp.where(jnp.any(jnp.isnan(u)), jnp.zeros_like(u), u)
            return self._energy_objective(u, r, f, corr, nn_params, norm_stats, self.apply_fn, p, bc_type=b_type, barrier_weight=bw) / f_norm

        input_args = (rho_p, f_ext, corrections_all, penalty, self.solve_cfg.bc_type, adaptive_barrier)

        if self.solve_cfg.solver_type == "NEWTON_CG":
            # Matrix-Free Newton-CG with Backtracking Line Search
            def cond_fn(state):
                u, it, g_norm, _ = state
                return (it < self.solve_cfg.newton_max_iter) & (g_norm > m_tol)

            def body_fn(state):
                u, it, g_norm, step_size = state
                
                # 1. Gradient
                g_fn = lambda x: grad(objective_norm)(x, input_args)
                g = g_fn(u)
                
                # 2. Hessian-Vector Product (Matrix-Free)
                def hvp(v):
                    return jax.jvp(g_fn, (u,), (v,))[1] + 1e-4 * v
                
                # 3. Solve H * du = -g using Conjugate Gradient
                du, _ = jax.scipy.sparse.linalg.cg(
                    hvp, -g, 
                    tol=self.solve_cfg.cg_tol, 
                    maxiter=self.solve_cfg.cg_max_iter
                )
                
                # 4. Backtracking Line Search
                def backtracking(alpha):
                    phi0 = objective_norm(u, input_args)
                    phi_prime0 = jnp.dot(g, du)
                    
                    def ls_cond(a):
                        phi_a = objective_norm(u + a * du, input_args)
                        # Armijo Condition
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
            
            # Determine success based on meeting tolerance
            is_success = jnp.where(gn <= m_tol, 0, 1) # 0 = SUCCESS, 1 = FAILURE
            sol = SolverResult(value=u_final, stats={'num_steps': its, 'final_alpha': final_alpha}, result=is_success)
        else:
            solver = optx.LBFGS(
                rtol=m_tol,
                atol=m_atol,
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
            # Detect divergence or failure to converge
            # We skip jnp.where on the enum result to avoid JAX type errors.
            # Divergence is caught via the rel_error and max_u checks in the App.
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
    
    def solve(self, rho_phys: jax.Array, u_guess: jax.Array, f_ext: jax.Array, penalty: float = 3.0, max_iter=None, tol=None, atol=None):
        # Inject prescribed displacements into the initial guess for stability
        if self.solve_cfg.bc_type == "DISPLACEMENT":
            u_guess = u_guess * self.fixed_dofs + f_ext * (1.0 - self.fixed_dofs)
            
        return self._jit_solve(self, u_guess, rho_phys, f_ext, self.nn_params, self.norm_stats, penalty, max_iter, tol, atol)

    def compute_full_state(self, rho_phys: jax.Array, u_sol: jax.Array, penalty: float = 3.0, f_ext: Optional[jax.Array] = None) -> Dict[str, jax.Array]:
        """User-facing entry point for JITed full state calculation."""
        # Use a dummy f_ext if not provided (only needed for energy calculation)
        f_val = f_ext if f_ext is not None else jnp.zeros_like(u_sol)
        return self._jit_full_state(self, rho_phys, u_sol, self.nn_params, self.norm_stats, penalty, f_val)

    def _compute_full_state_logic(self, rho_phys: jax.Array, u_sol: jax.Array, nn_params: Any, norm_stats: Any, penalty: float = 3.0, f_ext: jax.Array = None) -> Dict[str, jax.Array]:
        """JITable core logic for stress/strain retrieval."""
        u_elems = u_sol.reshape(-1, 3)[self.fea.conn]
        rho_facs = 1e-3 + rho_phys**penalty
        
        # 1. Compute/Retrieve Corrections (required for psi_neural_energy)
        is_uniform = jnp.all(jnp.abs(rho_phys - rho_phys[0]) < 1e-6)
        
        def _get_single_correction(_):
            p0, s0 = NeuralConstitutiveLaws.compute_zero_strain_corrections(rho_phys[0], nn_params, norm_stats, self.apply_fn)
            # Broadcast to match the shape of the batch correction
            p0_b = jnp.full((self.fea.n_elems,), p0)
            s0_b = jnp.broadcast_to(s0[None, ...], (self.fea.n_elems, 3, 3))
            return p0_b, s0_b
        
        def _get_batch_correction(_):
            return jax.vmap(lambda r: NeuralConstitutiveLaws.compute_zero_strain_corrections(r, nn_params, norm_stats, self.apply_fn))(rho_phys)
            
        psi0_batch, S0_batch = jax.lax.cond(is_uniform, _get_single_correction, _get_batch_correction, None)
        
        corrections_all = (psi0_batch, S0_batch)

        # 2. Determine current barrier weight
        f_norm_in = jnp.linalg.norm(f_ext) if f_ext is not None else 1.0
        adaptive_bw = self.solve_cfg.barrier_weight * jnp.maximum(1.0, f_norm_in * 5.0)

        def elem_physics(u_e, rho, dn_dx_stack, rho_fac, corrections):
            dn_avg = jnp.mean(dn_dx_stack, axis=0) # Integration over element
            F = jnp.eye(3) + u_e.T @ dn_avg
            C = F.T @ F
            E_gl = 0.5 * (C - jnp.eye(3))
            
            # --- Total Stress (with Barrier) ---
            def energy_total_f(F_in):
                return NeuralConstitutiveLaws.psi_neural_energy(
                     F_in, rho, nn_params, norm_stats, self.apply_fn,
                     corrections,
                     barrier_beta=self.solve_cfg.barrier_beta,
                     barrier_weight=adaptive_bw
                )
            
            psi_total, P_total = jax.value_and_grad(energy_total_f)(F)
            
            # --- Material Stress (No Barrier) ---
            def energy_mat_f(F_in):
                return NeuralConstitutiveLaws.psi_neural_energy(
                     F_in, rho, nn_params, norm_stats, self.apply_fn,
                     corrections,
                     barrier_beta=self.solve_cfg.barrier_beta,
                     barrier_weight=0.0
                )
            
            _ , P_mat = jax.value_and_grad(energy_mat_f)(F)

            psi_total *= rho_fac
            P_total *= rho_fac
            P_mat *= rho_fac
            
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

        state = vmap(elem_physics)(u_elems, rho_phys, self.fea.dN_dX_elems, rho_facs, jax.tree.map(lambda x: x, corrections_all))

        # Calculate Global Reaction Forces
        # We need the gradient of the internal energy wrt the UNMASKED displacement u_sol
        def internal_energy_unmasked(u):
            return self._energy_objective(u, rho_phys, jnp.zeros_like(u), corrections_all, nn_params, norm_stats, self.apply_fn, penalty, bc_type="RAW", barrier_weight=adaptive_bw)

        g_forces = grad(internal_energy_unmasked)(u_sol)
        
        # Reaction forces are the forces at the FIXED degrees of freedom
        # (Where the internal forces are balanced by external reaction)
        reaction_vec = g_forces * (1.0 - self.fixed_dofs)
        reaction_norm = jnp.linalg.norm(reaction_vec)

        return {
            **state, 
            "reaction_force": reaction_norm,
            "reaction_vector": reaction_vec.reshape(-1, 3)
        }
