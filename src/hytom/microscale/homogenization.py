import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, lax, hessian
import jaxopt
import optimistix as optx
try:
    import pyamg
except ImportError:
    pyamg = None

from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
import scipy.stats.qmc as qmc
import logging
from functools import partial
from typing import Optional, Dict, Any, Tuple, List, Union
from jaxtyping import Float, Int, Array
from hytom.material import (
    get_psi_fn, 
    NEOHOOKEAN_DEFAULT, 
    NEOHOOKEAN_RUBBER_MEDIUM, 
    NEOHOOKEAN_RUBBER_SOFT, 
    OGDEN_DEFAULT, 
    YEOH_DEFAULT
)

class VoxelHomogenization:
    """FEM-based homogenization solver for voxel lattice structures with periodic BCs.
    
    This class implements a finite element method (FEM) solver for computing
    homogenized material properties of lattice structures using periodic boundary
    conditions. It supports multiple optimization backends:
    - 'jaxopt_lbfgs': L-BFGS solver from jaxopt
    - 'optimistix_lbfgs': L-BFGS solver from optimistix (default)
    - 'optimistix_cg': Nonlinear Conjugate Gradient from optimistix
    - 'amg': Newton-Raphson scheme with Algebraic Multigrid (PyAMG)
    """
    
    def __init__(self, 
                 nodes: Union[np.ndarray, Array], 
                 connectivity: Union[np.ndarray, Array], 
                 material_params: Optional[Dict[str, Any]] = None, 
                 solver: str = 'optimistix_lbfgs'):
        
        if len(nodes) == 0:
            raise ValueError("Nodes array cannot be empty.")
        if len(connectivity) == 0:
            raise ValueError("Connectivity array cannot be empty.")
            
        self.nodes_np = np.array(nodes)
        self.nodes = jnp.array(nodes)
        self.connectivity = jnp.array(connectivity, dtype=int)
        
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError(f"Nodes must be of shape (N, 3), got {self.nodes.shape}")
        if self.connectivity.ndim != 2 or self.connectivity.shape[1] != 8:
             raise ValueError(f"Connectivity must be of shape (M, 8) for hexahedrons, got {self.connectivity.shape}")

        self.num_nodes = self.nodes.shape[0]
        self.num_elems = self.connectivity.shape[0]
        self.solver = solver.lower()

        valid_solvers = ['jaxopt_lbfgs', 'optimistix_lbfgs', 'optimistix_cg', 'amg']
        if self.solver not in valid_solvers:
            raise ValueError(f"Invalid solver '{self.solver}'. Valid options are {valid_solvers}")
        
        if self.solver == 'amg' and pyamg is None:
            raise ImportError("pyamg is required for the 'amg' solver. Install it with: pip install \"HyTOM[amg]\"")
        
        self.mins = np.min(nodes, axis=0)
        self.maxs = np.max(nodes, axis=0)
        self.dims = self.maxs - self.mins
        self.volume = jnp.prod(jnp.array(self.dims))
        
        # Setup periodic boundary conditions
        self.dof_indices, self.num_active_dofs = self._compute_pbc_map()
        
        # Precompute FEM matrices
        self.dN_dxi, self.weights = self._precompute_shape_derivs()
        
        # Optimized Jacobian Computation
        self.inv_J_geom, self.det_J_geom = self._precompute_jacobians_optimized()
        self.dN_dX = jnp.einsum('g n k, e g k j -> e g n j', self.dN_dxi, self.inv_J_geom)
        
        if material_params is None:
            material_params = {'model': 'neohookean'}
        self._setup_material_model(material_params)

    def _compute_pbc_map(self):
        """Map periodic boundary nodes using KDTree and Disjoint Set Union."""
        tol = 1e-4
        rows = []
        cols = []
        
        for d in range(3):
            min_mask = np.abs(self.nodes_np[:, d] - self.mins[d]) < tol
            max_mask = np.abs(self.nodes_np[:, d] - self.maxs[d]) < tol
            
            indices_min = np.where(min_mask)[0]
            indices_max = np.where(max_mask)[0]
            
            if len(indices_max) == 0: continue

            target_pts = self.nodes_np[indices_max].copy()
            target_pts[:, d] -= self.dims[d]
            
            tree = KDTree(self.nodes_np[indices_min])
            dists, query_res = tree.query(target_pts, k=1, workers=-1)
            query_res = np.asarray(query_res).flatten()
            
            valid_mask = dists < tol
            rows.extend(indices_max[valid_mask])
            cols.extend(indices_min[query_res[valid_mask]])

        if not rows:
            return jnp.arange(self.num_nodes), self.num_nodes

        # Add self connections
        rows.extend(range(self.num_nodes))
        cols.extend(range(self.num_nodes))
        
        n = self.num_nodes
        adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        n_components, labels = connected_components(csgraph=adj, directed=False, return_labels=True)
        
        _, inverse_indices = np.unique(labels, return_inverse=True)
        return jnp.array(inverse_indices), n_components

    def _precompute_shape_derivs(self):
        g = 1.0 / jnp.sqrt(3.0)
        pts = jnp.array([-g, g])
        xi, eta, zeta = jnp.meshgrid(pts, pts, pts, indexing='ij')
        xi, eta, zeta = xi.flatten(), eta.flatten(), zeta.flatten()
        weights = jnp.ones(8)
        
        signs = jnp.array([
            [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
            [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1]
        ])
        
        def compute_grad_N(r, s, t):
            dN_dr = 0.125 * signs[:, 0] * (1 + s * signs[:, 1]) * (1 + t * signs[:, 2])
            dN_ds = 0.125 * signs[:, 1] * (1 + r * signs[:, 0]) * (1 + t * signs[:, 2])
            dN_dt = 0.125 * signs[:, 2] * (1 + r * signs[:, 0]) * (1 + s * signs[:, 1])
            return jnp.stack([dN_dr, dN_ds, dN_dt], axis=1)

        dN_dxi = jax.vmap(compute_grad_N)(xi, eta, zeta)
        return dN_dxi, weights
    
    def _setup_material_model(self, material_params):
        model = material_params.get('model', 'neohookean').lower()
        is_incompressible = material_params.get('is_incompressible', False) 
        formulation = material_params.get('formulation', 'abaqus_standard')
        preset_name = material_params.get('preset', 'neohookean_default').lower()
        
        # Determine the material function from registry
        self.material_fn = get_psi_fn(model, is_incompressible, formulation)
        
        # Load default params if not provided
        if model == 'neohookean':
            presets_map = {
                'neohookean_default': NEOHOOKEAN_DEFAULT,
                'rubber_medium': NEOHOOKEAN_RUBBER_MEDIUM,
                'rubber_soft': NEOHOOKEAN_RUBBER_SOFT
            }
            self.material_params = presets_map.get(preset_name, NEOHOOKEAN_DEFAULT).copy()
        elif model == 'ogden':
            self.material_params = OGDEN_DEFAULT.copy()
        elif model == 'yeoh':
            self.material_params = YEOH_DEFAULT.copy()
        
        # Merge custom params
        self.material_params.update({k: v for k, v in material_params.items() 
                                    if k not in ['model', 'preset']})
        
        # Add is_incompressible to material_params for consistency if needed by materials
        self.material_params['is_incompressible'] = is_incompressible
        
        # Filter out non-numeric values (like 'description') that break JAX jit/vmap
        self.material_params = {k: v for k, v in self.material_params.items() 
                                if isinstance(v, (int, float, np.number, jnp.ndarray, bool))}

        logging.info(f"Material mode: {model} (is_incompressible={is_incompressible})")
        logging.info(f"Material parameters: {list(self.material_params.keys())}")

    def _precompute_jacobians_optimized(self):
        elem_X = jnp.array(self.nodes_np[self.connectivity])
        dN_dxi = jnp.array(self.dN_dxi)
        
        @jit
        def compute_all_jacobians(coords_all):
            J_geom = jnp.einsum('enj,gnk->egjk', coords_all, dN_dxi)
            inv_J = jax.vmap(jax.vmap(jnp.linalg.inv))(J_geom)
            det_J = jax.vmap(jax.vmap(jnp.linalg.det))(J_geom)
            return inv_J, det_J

        return compute_all_jacobians(elem_X)


    def expand_dofs(self, w_reduced_flat: Float[Array, "ndof"]) -> Float[Array, "n_nodes 3"]:
        """Expand reduced DOF vector to full nodal displacements."""
        return w_reduced_flat.reshape(self.num_active_dofs, 3)[self.dof_indices]
    
    def compute_stress_measures(self, P: Float[Array, "3 3"], F: Float[Array, "3 3"]) -> Dict[str, Union[Float[Array, "3 3"], float]]:
        """Compute all stress measures."""
        J = jnp.linalg.det(F)
        F_inv = jnp.linalg.inv(F)
        return {
            'PK1': P,
            'PK2': F_inv @ P, 
            'Cauchy': (1.0/J) * (P @ F.T),
            'J': J
        }

    def compute_local_stresses(self, w_reduced_flat: Float[Array, "ndof"], F_macro: Float[Array, "3 3"]) -> Dict[str, Array]:
        """Compute element-wise stress measures for visualization."""
        w_elem = self.expand_dofs(w_reduced_flat)[self.connectivity]
        grad_w = jnp.einsum('e n i, e g n j -> e g i j', w_elem, self.dN_dX)
        F_total = F_macro[None, None, :, :] + grad_w
        
        # Flatten for vectorized stress computation
        F_flat = F_total.reshape(-1, 3, 3)
        
        # 1. Compute Stresses (PK1)
        @jax.vmap
        def get_pk1(F_single):
            return jax.grad(self.material_fn)(F_single, self.material_params)
        
        P_flat = get_pk1(F_flat)

        # 2. Compute Strain Energy Density
        @jax.vmap
        def get_psi(F_single):
            return self.material_fn(F_single, self.material_params)
        
        Psi_flat = get_psi(F_flat)
        
        # Re-reshape to (elems, 8, ...)
        P_gauss = P_flat.reshape(self.num_elems, 8, 3, 3)
        Psi_gauss = Psi_flat.reshape(self.num_elems, 8)
        F_gauss = F_total # (elems, 8, 3, 3)
        
        # Element averaging (simple average over 8 Gauss points)
        P_elem = jnp.mean(P_gauss, axis=1)
        Psi_elem = jnp.mean(Psi_gauss, axis=1)
        F_elem = jnp.mean(F_gauss, axis=1)
        
        J_elem = jax.vmap(jnp.linalg.det)(F_elem)
        F_inv_elem = jax.vmap(jnp.linalg.inv)(F_elem)
        
        PK2_elem = jnp.einsum('e i j, e j k -> e i k', F_inv_elem, P_elem)
        Cauchy_elem = (1.0/J_elem[:, None, None]) * jnp.einsum('e i j, e k j -> e i k', P_elem, F_elem)
        
        # Return flattened 9-component tensors for VTK compatibility
        return {
            'PK2': PK2_elem.reshape(-1, 9),
            'cauchy_stress': Cauchy_elem.reshape(-1, 9),
            'J_local': J_elem,
            'strain_energy_density': Psi_elem
        }

    def compute_micro_jacobian_avg(self, w_reduced_flat: Float[Array, "ndof"], F_macro: Float[Array, "3 3"]) -> float:
        """Compute volume-weighted average of microscopic Jacobian."""
        w_elem = self.expand_dofs(w_reduced_flat)[self.connectivity]
        grad_w = jnp.einsum('e n i, e g n j -> e g i j', w_elem, self.dN_dX)
        F_total = F_macro[None, None, :, :] + grad_w
        
        # Flatten for vectorized determinant
        num_items = self.num_elems * 8
        F_flat = F_total.reshape(num_items, 3, 3)
        J_micro = jax.vmap(jnp.linalg.det)(F_flat).reshape(self.num_elems, 8)
        
        numerator = jnp.sum(J_micro * self.det_J_geom * self.weights)
        denominator = jnp.sum(self.det_J_geom * self.weights)
        return numerator / denominator

    def total_energy(self, w_reduced_flat: Float[Array, "ndof"], F_macro: Float[Array, "3 3"]) -> float:
        w_elem = self.expand_dofs(w_reduced_flat)[self.connectivity]
        grad_w = jnp.einsum('e n i, e g n j -> e g i j', w_elem, self.dN_dX)
        
        F_total = F_macro[None, None, :, :] + grad_w
        
        # Vectorized Evaluation via vmap
        num_items = self.num_elems * 8
        F_flat = F_total.reshape(num_items, 3, 3)
        
        psi_vals = jax.vmap(self.material_fn, in_axes=(0, None))(F_flat, self.material_params)
        
        # Reshape to (Elems, Gauss) and integrate
        return jnp.sum(jnp.sum(psi_vals.reshape(self.num_elems, 8) * self.det_J_geom * self.weights, axis=1))

    # --- JAX-based Solvers ---

    def _scan_step_jaxopt_lbfgs(self, carry, step_idx, F_target, n_total_steps, mode_id, solver_tol, solver_maxiter, mesh_id, gpu_id):
        w_prev = carry
        t = (step_idx + 1) / n_total_steps
        I = jnp.eye(3)
        F_step = I + t * (F_target - I)

        def energy_wrapper(w, F):
            return self.total_energy(w, F) / self.volume

        solver = jaxopt.LBFGS(fun=energy_wrapper, maxiter=solver_maxiter, tol=solver_tol, 
                             history_size=30, linesearch="backtracking")
        res = solver.run(w_prev, F=F_step)
        
        dE_dF = grad(lambda w, F: self.total_energy(w, F), argnums=1)(res.params, F_step)
        stress = self.compute_stress_measures(dE_dF / self.volume, F_step)
        J_micro = self.compute_micro_jacobian_avg(res.params, F_step)
        
        jax.debug.print(
            "Mesh {id} (GPU {gid}) | Mode {m} | Step {s:02d} | Iters: {i:03d} | Err: {e:.2e} | J: {j:.4f} | Jm: {jm:.4f}",
            id=mesh_id, gid=gpu_id, m=mode_id, s=step_idx+1, i=res.state.iter_num, e=res.state.error, j=stress['J'], jm=J_micro
        )
        
        return res.params, (res.params, F_step, res.state.value, 
                           stress['PK1'], stress['PK2'], stress['Cauchy'], stress['J'], J_micro,
                           res.state.iter_num, res.state.error)

    def _scan_step_optimistix_cg(self, carry, step_idx, F_target, n_total_steps, mode_id, solver_tol, solver_maxiter, mesh_id, gpu_id):
        w_prev = carry
        t = (step_idx + 1) / n_total_steps
        I = jnp.eye(3)
        F_step = I + t * (F_target - I)

        def energy_wrapper(w, args):
            F = args
            return self.total_energy(w, F) / self.volume

        solver = optx.NonlinearCG(rtol=solver_tol, atol=solver_tol)
        sol = optx.minimise(energy_wrapper, solver, w_prev, args=F_step, max_steps=solver_maxiter, throw=False)
        
        num_iters = sol.stats['num_steps']
        res_error = jnp.linalg.norm(jax.grad(energy_wrapper)(sol.value, F_step))
        
        dE_dF = grad(lambda w, F: self.total_energy(w, F), argnums=1)(sol.value, F_step)
        stress = self.compute_stress_measures(dE_dF / self.volume, F_step)
        J_micro = self.compute_micro_jacobian_avg(sol.value, F_step)
        
        jax.debug.print(
            "Mesh {id} (GPU {gid}) | Mode {m} | Step {s:02d} | Iters: {i:03d} | Err: {e:.2e} | J: {j:.4f} | Jm: {jm:.4f} | Status: {st}",
            id=mesh_id, gid=gpu_id, m=mode_id, s=step_idx+1, i=num_iters, e=res_error, j=stress['J'], jm=J_micro, st=sol.result
        )
        
        energy_val = energy_wrapper(sol.value, F_step)
        
        return sol.value, (sol.value, F_step, energy_val, 
                           stress['PK1'], stress['PK2'], stress['Cauchy'], stress['J'], J_micro,
                           num_iters, res_error)

    def _scan_step_optimistix_lbfgs(self, carry, step_idx, F_target, n_total_steps, mode_id, solver_tol, solver_maxiter, mesh_id, gpu_id):
        w_prev = carry
        t = (step_idx + 1) / n_total_steps
        I = jnp.eye(3)
        F_step = I + t * (F_target - I)
        
        def energy_wrapper(w, args): 
            return self.total_energy(w, args) / self.volume
        
        solver = optx.LBFGS(rtol=solver_tol, atol=solver_tol)
        sol = optx.minimise(energy_wrapper, solver, w_prev, args=F_step, max_steps=solver_maxiter, throw=False)
        
        num_iters = sol.stats['num_steps']
        res_error = jnp.linalg.norm(jax.grad(energy_wrapper)(sol.value, F_step))
        
        dE_dF = grad(lambda w, F: self.total_energy(w, F), argnums=1)(sol.value, F_step)
        stress = self.compute_stress_measures(dE_dF / self.volume, F_step)
        J_micro = self.compute_micro_jacobian_avg(sol.value, F_step)
        
        jax.debug.print(
            "Mesh {id} (GPU {gid}) | Mode {m} | Step {s:02d} | Iters: {i:03d} | Err: {e:.2e} | J: {j:.4f} | Jm: {jm:.4f} | Status: {st}",
            id=mesh_id, gid=gpu_id, m=mode_id, s=step_idx+1, i=num_iters, e=res_error, j=stress['J'], jm=J_micro, st=sol.result
        )
        
        energy_val = energy_wrapper(sol.value, F_step)
        
        return sol.value, (sol.value, F_step, energy_val, 
                           stress['PK1'], stress['PK2'], stress['Cauchy'], stress['J'], J_micro,
                           num_iters, res_error)

    def _scan_step_relaxed_uniaxial(self, carry, step_idx, f11_target, n_total_steps, mode_id, solver_tol, solver_maxiter, mesh_id, gpu_id):
        """Scan step for uniaxial tension with relaxed transverse dimensions."""
        w_prev, f_trans_prev = carry # f_trans_prev is (f22, f33)
        
        t = (step_idx + 1) / n_total_steps
        f11_step = 1.0 + t * (f11_target - 1.0)
        
        def energy_objective(vars, args):
            # vars = [w_reduced_flat, f22, f33]
            w = vars[:-2]
            f22, f33 = vars[-2], vars[-1]
            F_macro = jnp.array([
                [args, 0.0, 0.0],
                [0.0, f22, 0.0],
                [0.0, 0.0, f33]
            ])
            return self.total_energy(w, F_macro) / self.volume

        vars_init = jnp.concatenate([w_prev, f_trans_prev])
        
        # Use LBFGS for the joint optimization
        solver = optx.LBFGS(rtol=solver_tol, atol=solver_tol)
        sol = optx.minimise(energy_objective, solver, vars_init, args=f11_step, max_steps=solver_maxiter, throw=False)
        
        w_new = sol.value[:-2]
        f_trans_new = sol.value[-2:]
        F_final = jnp.array([
            [f11_step, 0.0, 0.0],
            [0.0, f_trans_new[0], 0.0],
            [0.0, 0.0, f_trans_new[1]]
        ])
        
        num_iters = sol.stats['num_steps']
        res_error = jnp.linalg.norm(jax.grad(energy_objective)(sol.value, f11_step))
        
        dE_dF = grad(lambda w, F: self.total_energy(w, F), argnums=1)(w_new, F_final)
        stress = self.compute_stress_measures(dE_dF / self.volume, F_final)
        J_micro = self.compute_micro_jacobian_avg(w_new, F_final)
        
        jax.debug.print(
            "Mesh {id} (GPU {gid}) | Uniaxial-X | Step {s:02d} | Iters: {i:03d} | Err: {e:.2e} | f22: {f22:.4f} | f33: {f33:.4f} | Status: {st}",
            id=mesh_id, gid=gpu_id, s=step_idx+1, i=num_iters, e=res_error, 
            f22=f_trans_new[0], f33=f_trans_new[1], st=sol.result
        )
        
        energy_val = energy_objective(sol.value, f11_step)
        
        return (w_new, f_trans_new), (w_new, F_final, energy_val, 
                                     stress['PK1'], stress['PK2'], stress['Cauchy'], stress['J'], J_micro,
                                     num_iters, res_error)

    @partial(jit, static_argnums=(0, 2, 4, 5, 6, 7))
    def solve_path_scan(self, F_target: Float[Array, "3 3"], n_steps: int = 10, mode_id: int = 0, 
                        mesh_id: int = 0, solver_tol: float = 1e-4, solver_maxiter: int = 1000, gpu_id: int = 0) -> Tuple[Array, ...]:
        w_init = jnp.zeros(self.num_active_dofs * 3)
        
        if self.solver == 'jaxopt_lbfgs':
            scan_fn = partial(self._scan_step_jaxopt_lbfgs, F_target=F_target, n_total_steps=n_steps, 
                              mode_id=mode_id, mesh_id=mesh_id, gpu_id=gpu_id, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
        elif self.solver == 'optimistix_cg':
            scan_fn = partial(self._scan_step_optimistix_cg, F_target=F_target, n_total_steps=n_steps, 
                              mode_id=mode_id, mesh_id=mesh_id, gpu_id=gpu_id, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
        elif self.solver == 'optimistix_lbfgs':
            scan_fn = partial(self._scan_step_optimistix_lbfgs, F_target=F_target, n_total_steps=n_steps, 
                              mode_id=mode_id, mesh_id=mesh_id, gpu_id=gpu_id, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
        else:
            raise ValueError(f"solve_path_scan does not support solver '{self.solver}'")
            
        _, results = lax.scan(scan_fn, w_init, jnp.arange(n_steps))
        return results

    @partial(jit, static_argnums=(0, 2, 3, 4, 5, 6))
    def solve_uniaxial_path(self, f11_target: float = 1.1, n_steps: int = 10, 
                            mesh_id: int = 0, solver_tol: float = 1e-4, solver_maxiter: int = 1000, gpu_id: int = 0) -> Tuple[Array, ...]:
        """Solves a uniaxial tension path allowing for transverse relaxation."""
        w_init = jnp.zeros(self.num_active_dofs * 3)
        f_trans_init = jnp.array([1.0, 1.0])
        
        scan_fn = partial(self._scan_step_relaxed_uniaxial, f11_target=f11_target, n_total_steps=n_steps, 
                          mode_id=0, mesh_id=mesh_id, gpu_id=gpu_id, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
                          
        _, results = lax.scan(scan_fn, (w_init, f_trans_init), jnp.arange(n_steps))
        return results

    # --- AMG-based Solver Methods ---

    def _assemble_stiffness_and_residual(self, w_reduced_flat, F_macro):
        energy_fn = lambda w: self.total_energy(w, F_macro)
        residual = grad(energy_fn)(w_reduced_flat)
        
        def element_energy(w_e, F_m, e_idx):
            grad_w = jnp.einsum('n i, g n j -> g i j', w_e, self.dN_dX[e_idx])
            F_total = F_m[None, :, :] + grad_w
            F_flat = F_total.reshape(8, 3, 3)
            psi_vals = jax.vmap(self.material_fn, in_axes=(0, None))(F_flat, self.material_params)
            return jnp.sum(psi_vals * self.det_J_geom[e_idx] * self.weights)

        w_all_full = w_reduced_flat.reshape(self.num_active_dofs, 3)[self.dof_indices]
        w_elems = w_all_full[self.connectivity]
        
        @jit
        def compute_all_elem_k(w_es, F_m):
            def single_k(w_e, det_J, dN):
                def obj(we):
                    gw = jnp.einsum('ni,gnj->gij', we, dN)
                    Ft = F_m[None, :, :] + gw
                    pv = jax.vmap(self.material_fn, in_axes=(0, None))(Ft.reshape(8,3,3), self.material_params)
                    return jnp.sum(pv * det_J * self.weights)
                return hessian(obj)(w_e)
            return jax.vmap(single_k)(w_es, self.det_J_geom, self.dN_dX)

        all_k = compute_all_elem_k(w_elems, F_macro) # (elems, 8, 3, 8, 3)
        all_k_flat = all_k.reshape(self.num_elems, 24, 24)
        
        dof_map = self.dof_indices[self.connectivity] # (elems, 8)
        element_dofs = (dof_map[:, :, None] * 3 + jnp.array([0, 1, 2])[None, None, :]).reshape(-1, 24)
        
        rows = np.repeat(element_dofs, 24, axis=1).flatten()
        cols = np.tile(element_dofs, (1, 24)).flatten()
        data = np.array(all_k_flat).flatten()
        
        if np.any(np.isnan(data)):
            raise ValueError("NaNs detected in stiffness matrix assembly.")
        if np.any(np.isinf(data)):
            raise ValueError("Infs detected in stiffness matrix assembly.")

        size = self.num_active_dofs * 3
        # Remove rigid body translation by pinning the first active node (3 DOFs)
        pin_dofs = [0, 1, 2] # First active node
        
        mask = ~np.isin(rows, pin_dofs) & ~np.isin(cols, pin_dofs)
        rows_f = rows[mask]
        cols_f = cols[mask]
        data_f = data[mask]
        
        rows_p = np.concatenate([rows_f, pin_dofs])
        cols_p = np.concatenate([cols_f, pin_dofs])
        data_p = np.concatenate([data_f, np.ones(3)])
        
        K_pinned = csr_matrix((data_p, (rows_p, cols_p)), shape=(size, size))
        
        res_np = np.array(residual).copy()
        res_np[pin_dofs] = 0.0
        
        return K_pinned, res_np

    def solve_step_amg(self, w_init, F_macro, tol=1e-5, max_iter=20):
        w = np.array(w_init)
        
        for i in range(max_iter):
            K, res = self._assemble_stiffness_and_residual(jnp.array(w), F_macro)
            res_norm = np.linalg.norm(res)
            
            if res_norm < tol:
                logging.info(f"Newton converged at iter {i}, res: {res_norm:.2e}")
                break
                
            ml = pyamg.smoothed_aggregation_solver(K)
            dw = ml.solve(-res, tol=1e-8)
            w += dw
            
            if i == max_iter - 1:
                logging.warning(f"Newton did NOT converge, final res: {res_norm:.2e}")
        
        return jnp.array(w)

    def solve_path_amg(self, F_target, n_steps=10, tol=1e-5, max_iter=20):
        w_curr = jnp.zeros(self.num_active_dofs * 3)
        
        ws, Fs, Psis, Ps, Ss, Sigs, Js, Js_micro, Iters, Errs = [], [], [], [], [], [], [], [], [], []
        
        for step in range(n_steps):
            t = (step + 1) / n_steps
            F_step = jnp.eye(3) + t * (jnp.array(F_target) - jnp.eye(3))
            
            logging.info(f"Step {step+1}/{n_steps}, F_step determinant: {jnp.linalg.det(F_step):.4f}")
            # Note: solve_step_amg returns jnp.array
            w_curr = self.solve_step_amg(w_curr, F_step, tol=tol, max_iter=max_iter)
            
            energy_val = self.total_energy(w_curr, F_step)
            # Re-compute stress etc for consistency
            dE_dF = grad(lambda F: self.total_energy(w_curr, F))(F_step)
            stress = self.compute_stress_measures(dE_dF / self.volume, F_step)
            
            ws.append(w_curr)
            Fs.append(F_step)
            Psis.append(energy_val)
            Ps.append(stress['PK1'])
            Ss.append(stress['PK2'])
            Sigs.append(stress['Cauchy'])
            Js.append(stress['J'])
            J_micro = self.compute_micro_jacobian_avg(w_curr, F_step)
            Js_micro.append(J_micro)
            Iters.append(0) # Not tracked in currently simple amg loop, could be added
            Errs.append(0.0)
            
        return (jnp.stack(ws), jnp.stack(Fs), jnp.stack(Psis), jnp.stack(Ps), 
                jnp.stack(Ss), jnp.stack(Sigs), jnp.stack(Js), jnp.stack(Js_micro), jnp.array(Iters), jnp.array(Errs))

    def solve_path(self, F_target: Union[np.ndarray, Array], n_steps: int = 10, mode_id: int = 0, 
                   mesh_id: int = 0, solver_tol: float = 1e-4, solver_maxiter: int = 1000, gpu_id: int = 0) -> Tuple[Array, ...]:
        """Unified method to solve deformation paths depending on the selected solver."""
        if self.solver == 'amg':
            return self.solve_path_amg(F_target, n_steps=n_steps, tol=solver_tol, max_iter=solver_maxiter)
        else:
            return self.solve_path_scan(F_target, n_steps=n_steps, mode_id=mode_id, mesh_id=mesh_id, 
                                        solver_tol=solver_tol, solver_maxiter=solver_maxiter, gpu_id=gpu_id)

    @staticmethod
    def get_standard_deformation_modes(f_min=0.9, f_max=1.1):
        s_pos = f_max - 1.0
        s_neg = 1.0 - f_min
        # Default symmetric shear for now (could be expanded)
        s_shear = f_max - 1.0 
        
        return {
            'Uniaxial Tension X': lambda: np.array([[1+s_pos, 0, 0], [0, 1, 0], [0, 0, 1]]),
            'Uniaxial Tension Y': lambda: np.array([[1, 0, 0], [0, 1+s_pos, 0], [0, 0, 1]]),
            'Uniaxial Tension Z': lambda: np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1+s_pos]]),
            'Uniaxial Compression X': lambda: np.array([[1-s_neg, 0, 0], [0, 1, 0], [0, 0, 1]]),
            'Uniaxial Compression Y': lambda: np.array([[1, 0, 0], [0, 1-s_neg, 0], [0, 0, 1]]),
            'Uniaxial Compression Z': lambda: np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1-s_neg]]),
            'Simple Shear XY': lambda: np.array([[1, s_shear, 0], [0, 1, 0], [0, 0, 1]]),
            'Simple Shear YZ': lambda: np.array([[1, 0, 0], [0, 1, s_shear], [0, 0, 1]]),
            'Simple Shear ZX': lambda: np.array([[1, 0, s_shear], [0, 1, 0], [0, 0, 1]]),
            'Simple Shear YX': lambda: np.array([[1, 0, 0], [s_shear, 1, 0], [0, 0, 1]]),
            'Simple Shear ZY': lambda: np.array([[1, 0, 0], [0, 1, 0], [0, s_shear, 1]]),
            'Simple Shear XZ': lambda: np.array([[1, 0, 0], [0, 1, 0], [s_shear, 0, 1]]),
            'Biaxial Tension XY': lambda: np.array([[1+s_pos, 0, 0], [0, 1+s_pos, 0], [0, 0, 1]]),
            'Biaxial Tension YZ': lambda: np.array([[1, 0, 0], [0, 1+s_pos, 0], [0, 0, 1+s_pos]]),
            'Biaxial Tension ZX': lambda: np.array([[1+s_pos, 0, 0], [0, 1, 0], [0, 0, 1+s_pos]]),
            'Volumetric Compression': lambda: np.array([[1-s_neg, 0, 0], [0, 1-s_neg, 0], [0, 0, 1-s_neg]]),
            'Volumetric Expansion': lambda: np.array([[1+s_pos, 0, 0], [0, 1+s_pos, 0], [0, 0, 1+s_pos]])
        }
    
    @staticmethod
    def get_random_deformation_modes(n_samples, f_min=0.9, f_max=1.1, seed=42):
        rng = np.random.RandomState(seed)
        modes = []
        # Perturbations around I in [f_min-1, f_max-1]
        for i in range(n_samples):
            perturb = rng.uniform(f_min - 1.0, f_max - 1.0, (3, 3))
            F = np.eye(3) + perturb
            while np.linalg.det(F) < 0.1: # Stability check
                perturb = rng.uniform(f_min - 1.0, f_max - 1.0, (3, 3))
                F = np.eye(3) + perturb
            modes.append((F, f"Random_Mode_{i:03d}"))
        return modes

    @staticmethod
    def get_lhs_deformation_modes(n_samples, f_min=0.9, f_max=1.1, seed=42):
        """Generate N deformation modes using Latin Hypercube Sampling (LHS)."""
        sampler = qmc.LatinHypercube(d=9, seed=seed)
        sample = sampler.random(n=n_samples)
        
        # Scale samples from [0, 1] to [f_min-1, f_max-1]
        l_bounds = np.full(9, f_min - 1.0)
        u_bounds = np.full(9, f_max - 1.0)
        perturbations = qmc.scale(sample, l_bounds, u_bounds)
        
        modes = []
        for i in range(n_samples):
            perturb = perturbations[i].reshape(3, 3)
            F = np.eye(3) + perturb
            
            # Basic stability check
            max_retries = 10
            retries = 0
            while np.linalg.det(F) < 0.1 and retries < max_retries:
                # If invalid, generate a new single random sample for this slot
                single_sample = qmc.LatinHypercube(d=9, seed=seed+i+retries).random(n=1)
                perturb = qmc.scale(single_sample, l_bounds, u_bounds).reshape(3, 3)
                F = np.eye(3) + perturb
                retries += 1
                
            modes.append((F, f"LHS_Mode_{i:03d}"))
        return modes
