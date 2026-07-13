
import os
# Enable persistent JAX compilation cache across batch runs
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"
import glob
import time
import multiprocessing
import numpy as np
import logging
import meshio
from typing import Optional, Dict, Any
# Set logging for visualization utilities
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def get_gpu_count():
    """Detect number of NVIDIA GPUs available on the system."""
    import subprocess
    try:
        res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=2)
        if res.returncode == 0:
            lines = [l for l in res.stdout.strip().split('\n') if l]
            return len(lines)
    except Exception:
        pass
    return 0

def generate_data_for_voxel_mesh(mesh_path, output_dir, steps_per_target=10, f_min=0.9, f_max=1.1, 
                                 material_params=None, solver_type='jaxopt_lbfgs', solver_tol=1e-4, solver_maxiter=1000,
                                 include_random=False, n_random_samples=50, random_seed=42, sampling_type='random',
                                 save_vtk=False, save_pvd=False, log_lock=None):
    start_time = time.time()
    
    filename = os.path.basename(mesh_path)
    mesh_name = os.path.splitext(filename)[0]
    mesh_output_dir = os.path.join(output_dir, mesh_name)
    os.makedirs(mesh_output_dir, exist_ok=True)
    
    log_path = os.path.join(mesh_output_dir, f"{mesh_name}_convergence.log")
    mesh_id = abs(hash(mesh_name)) % 10000 
    
    print(f" > Processing: {filename} (ID: {mesh_id})")
    
    import meshio
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from .homogenization import VoxelHomogenization

    try:
        mesh = meshio.read(mesh_path)
        cells = None
        for block in mesh.cells:
            if block.type == "hexahedron":
                cells = block.data
                break
        if cells is None:
            cells = mesh.cells_dict.get('hexahedron')
        if cells is None:
            print("Error: No hexahedron cells found.")
            return
        solver = VoxelHomogenization(mesh.points, cells, material_params=material_params, solver=solver_type)
    except Exception as e:
        print(f"Error init {mesh_name}: {e}")
        return

    from .homogenization import VoxelHomogenization
    modes = VoxelHomogenization.get_standard_deformation_modes(f_min=f_min, f_max=f_max)
    target_list = [(func(), name) for name, func in modes.items()]
    
    if include_random:
        current_seed = random_seed + mesh_id
        if sampling_type == 'lhs':
            r_modes = VoxelHomogenization.get_lhs_deformation_modes(n_random_samples, f_min=f_min, f_max=f_max, seed=current_seed)
        else:
            r_modes = VoxelHomogenization.get_random_deformation_modes(n_random_samples, f_min=f_min, f_max=f_max, seed=current_seed)
        target_list.extend(r_modes)
    
    log_exists = os.path.exists(log_path)
    if not log_exists:
        with (log_lock if log_lock else open(os.devnull, 'w')): # Placeholder if no lock
            if not os.path.exists(log_path):
                with open(log_path, 'w') as log:
                    log.write(f"Convergence Log for {mesh_name}\n")
                    log.write(f"{'='*85}\n")
                    log.write(f"{'Mode':<20} | {'Step':<5} | {'Iters':<6} | {'Error':<12} | {'Time (s)':<10} | {'Jacobian':<10} | {'J_micro'}\n")
                    log.write(f"{'-'*110}\n")

    for i, (F_tgt, label) in enumerate(target_list):
        process_single_mode(solver, mesh_name, mesh_output_dir, mesh_path, mesh_id, i, F_tgt, label, 
                            steps_per_target, solver_tol, solver_maxiter, log_path, log_lock, save_vtk, save_pvd)

    end_time = time.time()
    total_duration = end_time - start_time
    print(f" > Finished {filename} (ID: {mesh_id}) in {total_duration:.2f} seconds.")

def process_single_mode(solver, mesh_name, mesh_output_dir, mesh_path, mesh_id, i, F_tgt, label, 
                        steps_per_target, solver_tol, solver_maxiter, log_path, log_lock, save_vtk, save_pvd):
    import os
    import time
    import numpy as np
    import jax.numpy as jnp
    import multiprocessing
    
    clean_label = label.replace(" ", "_").replace("/", "-")
    save_path = os.path.join(mesh_output_dir, f"{mesh_name}_mode_{i:02d}_{clean_label}.npz")

    if os.path.exists(save_path):
        return

    try:
        num_gpus = get_gpu_count()
        process_identity = multiprocessing.current_process()._identity
        process_id = process_identity[0] if process_identity else 1
        gpu_id = (process_id - 1) % num_gpus if num_gpus > 0 else 0

        mode_start = time.time()
        w_stack, Fs, Psis, Ps, Ss, Sigmas, Js, Js_micro, Iters, Errs = solver.solve_path(
            jnp.array(F_tgt), n_steps=steps_per_target, mode_id=i, mesh_id=mesh_id, 
            solver_tol=solver_tol, solver_maxiter=solver_maxiter, gpu_id=gpu_id
        )
        Psis.block_until_ready()
        mode_end = time.time()
        mode_duration = mode_end - mode_start
        
        # Write to log with lock
        log_entry = ""
        J_np = np.array(Js)
        Jm_np = np.array(Js_micro)
        Iter_np = np.array(Iters)
        Err_np = np.array(Errs)
        
        for step in range(steps_per_target):
            time_str = f"{mode_duration:10.2f}" if step == steps_per_target - 1 else f"{'':10s}"
            log_entry += f"{label:<20} | {step+1:<5} | {Iter_np[step]:<6} | {Err_np[step]:<12.2e} | {time_str} | {J_np[step]:<10.4f} | {Jm_np[step]:.4f}\n"

        if log_lock:
            with log_lock:
                with open(log_path, 'a') as log:
                    log.write(log_entry)
        else:
            with open(log_path, 'a') as log:
                log.write(log_entry)
        
        np.savez(save_path, F=np.array(Fs), Psi=np.array(Psis), PK1=np.array(Ps), 
                 PK2=np.array(Ss), Cauchy=np.array(Sigmas), J=np.array(Js), J_micro=np.array(Js_micro))
                 
        if save_vtk or save_pvd:
            # Import within function to ensure availability
            from .micro_utils import export_vtk_with_stress, write_pvd
            vtu_files = []
            w_np = np.array(w_stack)
            F_np = np.array(Fs)
            for step in range(steps_per_target):
                step_w = w_np[step]
                step_disp = np.array(solver.expand_dofs(step_w))
                
                # Compute local stresses for VTU
                local_fields = solver.compute_local_stresses(jnp.array(step_w), jnp.array(F_np[step]))
                local_fields_np = {k: np.array(v) for k, v in local_fields.items()}

                vtu_basename = f"{mesh_name}_mode_{i:02d}_{clean_label}_step_{step:02d}.vtu"
                vtu_path = os.path.join(mesh_output_dir, vtu_basename)
                export_vtk_with_stress(mesh_path, step_disp, vtu_path, F_macro=F_np[step], cell_data=local_fields_np)
                vtu_files.append(vtu_basename)
            if save_pvd:
                pvd_path = os.path.join(mesh_output_dir, f"{mesh_name}_mode_{i:02d}_{clean_label}.pvd")
                write_pvd(pvd_path, vtu_files)
                
    except Exception as e:
        err_msg = f"\nCRITICAL ERROR in Mode {i}: {str(e)}\n"
        if log_lock:
            with log_lock:
                with open(log_path, 'a') as log: log.write(err_msg)
        else:
            with open(log_path, 'a') as log: log.write(err_msg)
        print(f"ERROR {mesh_name} Mode {i}: {e}")

def generate_single_mode_worker(task_args):
    """Worker function for a single mode of a single mesh."""
    (mesh_path, output_dir, F_tgt, label, mode_id, mesh_id, steps, f_min, f_max, 
     material_params, solver_type, solver_tol, solver_maxiter, log_lock, save_vtk, save_pvd) = task_args
    
    import os
    import jax
    jax.config.update("jax_enable_x64", True)
    import meshio
    from .homogenization import VoxelHomogenization
    
    filename = os.path.basename(mesh_path)
    mesh_name = os.path.splitext(filename)[0]
    mesh_output_dir = os.path.join(output_dir, mesh_name)
    os.makedirs(mesh_output_dir, exist_ok=True)
    log_path = os.path.join(mesh_output_dir, f"{mesh_name}_convergence.log")

    # Check if file exists early to avoid solver init
    clean_label = label.replace(" ", "_").replace("/", "-")
    save_path = os.path.join(mesh_output_dir, f"{mesh_name}_mode_{mode_id:02d}_{clean_label}.npz")
    if os.path.exists(save_path):
        return

    # Init log header if needed
    if not os.path.exists(log_path):
        with log_lock:
            if not os.path.exists(log_path): # Double check
                with open(log_path, 'w') as log:
                    log.write(f"Convergence Log for {mesh_name} (Parallel Modes)\n")
                    log.write(f"{'='*85}\n")
                    log.write(f"{'Mode':<20} | {'Step':<5} | {'Iters':<6} | {'Error':<12} | {'Time (s)':<10} | {'Jacobian':<10} | {'J_micro'}\n")
                    log.write(f"{'-'*110}\n")

    try:
        mesh = meshio.read(mesh_path)
        cells = None
        for block in mesh.cells:
            if block.type == "hexahedron":
                cells = block.data
                break
        if cells is None: cells = mesh.cells_dict.get('hexahedron')
        
        solver = VoxelHomogenization(mesh.points, cells, material_params=material_params, solver=solver_type)
        
        process_single_mode(solver, mesh_name, mesh_output_dir, mesh_path, mesh_id, mode_id, F_tgt, label, 
                            steps, solver_tol, solver_maxiter, log_path, log_lock, save_vtk, save_pvd)
    except Exception as e:
        print(f"Error in single mode worker ({mesh_name}, {label}): {e}")

def init_worker():
    import multiprocessing
    import os
    import jax
    
    num_gpus = get_gpu_count()
    if num_gpus > 0:
        process_identity = multiprocessing.current_process()._identity
        process_id = process_identity[0] if process_identity else 1
        gpu_id = (process_id - 1) % num_gpus 
        
        # Explicitly tell JAX to use a specific physical GPU for this process
        try:
            gpus = jax.devices('gpu')
            if len(gpus) > gpu_id:
                jax.config.update("jax_default_device", gpus[gpu_id])
                print(f"[HyTOM Worker {process_id}] Pinned to GPU {gpu_id}: {gpus[gpu_id]}")
            else:
                print(f"[HyTOM Worker {process_id}] GPU {gpu_id} not available. Using default.")
        except Exception as e:
            print(f"[HyTOM Worker {process_id}] GPU assignment failed: {e}")
    
    # Disable preallocation to allow multiple processes per GPU
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    jax.config.update("jax_enable_x64", True)

def generate_all_voxel(steps=10, f_min=0.9, f_max=1.1, material_params=None, solver_type='optimistix_lbfgs', solver_tol=1e-4, solver_maxiter=1000, 
                       n_processes=None, workers_per_gpu=1, include_random=False, n_random_samples=5, random_seed=42, sampling_type='random',
                       mesh_dir=None, output_dir=None, mesh_pattern=None, file_list=None, save_vtk=False, save_pvd=False, parallel_modes=False):
    
    from functools import partial
    import multiprocessing
    
    if file_list is not None:
        files = sorted(file_list)
    else:
        if mesh_dir is None or mesh_pattern is None:
            print("\nCRITICAL ERROR: mesh_dir or mesh_pattern is None and no file_list provided.")
            import sys
            sys.exit(1)
        search_path = os.path.join(mesh_dir, mesh_pattern)
        files = sorted(glob.glob(search_path))
    
    if not files:
        if file_list is not None:
            print("CRITICAL ERROR: Provided file_list is empty.")
        else:
            print(f"CRITICAL ERROR: No mesh files found matching: {search_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    if n_processes is None: 
        num_gpus = get_gpu_count()
        if num_gpus > 0:
            n_processes = num_gpus
            print(f"[HyTOM] Detected {num_gpus} GPUs.")
        else:
            n_processes = (multiprocessing.cpu_count() // 2 or 1)
            print(f"[HyTOM] No GPUs detected. Using {n_processes} CPU core(s) as base.")
    
    total_workers = n_processes * workers_per_gpu
    
    try:
        ctx = multiprocessing.get_context('spawn')
    except Exception:
        ctx = multiprocessing
        
    # Use Manager for Lock from the correct context
    manager = ctx.Manager()
    log_lock = manager.Lock()

    if parallel_modes:
        print(f"[HyTOM] Mode: Parallel All Modes enabled. Generating task list...")
        from .homogenization import VoxelHomogenization
        all_tasks = []
        for fpath in files:
            fname = os.path.basename(fpath)
            mesh_name = os.path.splitext(fname)[0]
            mesh_id = abs(hash(mesh_name)) % 10000
            
            modes = VoxelHomogenization.get_standard_deformation_modes(f_min=f_min, f_max=f_max)
            target_list = [(func(), name) for name, func in modes.items()]
            
            if include_random:
                current_seed = random_seed + mesh_id
                if sampling_type == 'lhs':
                    r_modes = VoxelHomogenization.get_lhs_deformation_modes(n_random_samples, f_min=f_min, f_max=f_max, seed=current_seed)
                else:
                    r_modes = VoxelHomogenization.get_random_deformation_modes(n_random_samples, f_min=f_min, f_max=f_max, seed=current_seed)
                target_list.extend(r_modes)
            
            for i, (F_tgt, label) in enumerate(target_list):
                all_tasks.append((fpath, output_dir, F_tgt, label, i, mesh_id, steps, f_min, f_max, 
                                 material_params, solver_type, solver_tol, solver_maxiter, log_lock, save_vtk, save_pvd))
        
        print(f"Processing {len(all_tasks)} total tasks (flattened) with {total_workers} workers.")
        with ctx.Pool(processes=total_workers, initializer=init_worker) as pool:
            pool.map(generate_single_mode_worker, all_tasks, chunksize=1)
            
    else:
        worker_func = partial(generate_data_for_voxel_mesh, output_dir=output_dir, steps_per_target=steps, f_min=f_min, f_max=f_max,
                              material_params=material_params, solver_type=solver_type, solver_tol=solver_tol, solver_maxiter=solver_maxiter,
                              include_random=include_random, n_random_samples=n_random_samples, random_seed=random_seed, sampling_type=sampling_type,
                              save_vtk=save_vtk, save_pvd=save_pvd, log_lock=log_lock)
        
        print(f"Processing {len(files)} meshes with {total_workers} workers.")
        with ctx.Pool(processes=total_workers, initializer=init_worker) as pool:
            pool.map(worker_func, files, chunksize=1)

def write_pvd(pvd_path, vtu_filenames):
    """Writes a ParaView PVD file using manual string formatting."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1">',
        '  <Collection>'
    ]
    for i, vtu_fname in enumerate(vtu_filenames):
        lines.append(f'    <DataSet timestep="{float(i)}" group="" part="0" file="{vtu_fname}"/>')
    lines.extend([
        '  </Collection>',
        '</VTKFile>'
    ])
    with open(pvd_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logging.info(f"PVD saved to: {pvd_path}")

def export_vtk_with_stress(mesh_file: str, displacement: np.ndarray, output_path: str, F_macro: Optional[np.ndarray] = None, cell_data: Optional[Dict[str, Any]] = None):
    """
    Export mesh with displacement and multiple cell-centered fields for ParaView using meshio.
    
    Args:
        mesh_file: Path to input mesh
        displacement: Nodal displacement field (fluctuation)
        output_path: Path to save result
        F_macro: Macro-scale deformation gradient
        cell_data: Dictionary of cell-centered fields (keys: names, values: arrays)
    """
    mesh = meshio.read(mesh_file)
    X = mesh.points
    
    # Calculate total displacement if F_macro is provided
    point_data = {'fluctuation_displacement': displacement}
    if F_macro is not None:
        F = np.array(F_macro)
        I = np.eye(3)
        # u_total = (F - I) @ X + w
        total_disp = (X @ (F - I).T) + displacement
        point_data['displacement'] = total_disp # Name as 'displacement' for ParaView default
    else:
        point_data['displacement'] = displacement

    def compute_von_mises_cauchy(sigma_flat):
        # ParaView tensors are often flattened as 9 components
        sigma = sigma_flat.reshape(3, 3) if sigma_flat.size == 9 else sigma_flat
        if sigma.ndim != 2: return 0.0
        
        s_dev = sigma - np.trace(sigma)/3.0 * np.eye(3)
        return np.sqrt(max(3.0/2.0 * np.sum(s_dev**2), 0.0))

    final_cell_data = {}
    if cell_data:
        for key, val in cell_data.items():
            val_np = np.array(val)
            # If it's a 3x3 tensor field (9 components), try to add von Mises if it's Cauchy
            if key.lower() in ['cauchy_stress', 'sigma'] and val_np.shape[-1] == 9:
                vm = np.array([compute_von_mises_cauchy(s) for s in val_np])
                final_cell_data['von_mises_stress'] = [vm]
            
            # Meshio expects cell data as a list of arrays (one per cell block)
            final_cell_data[key] = [val_np]

    mesh_out = meshio.Mesh(
        points=X,
        cells=mesh.cells,
        point_data=point_data,
        cell_data=final_cell_data
    )
    mesh_out.write(output_path)
    logging.info(f"VTK saved to: {output_path}")
