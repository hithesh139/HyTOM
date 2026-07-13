import os
import multiprocessing
import subprocess
from typing import Callable, Union, Sequence, Any, Optional, Dict, List

# NOTE: We do NOT import jax here at the top level. 
# It must be imported inside or after setup_jax_environment()
# to ensure environment variables like JAX_PLATFORMS are respected.

def setup_jax_environment():
    """
    Sets up environment variables for JAX and backend libraries.
    Should be called before any JAX initialization or imports that might trigger it.
    """
    # 1. Threading Optimization
    # Default to 1 thread per worker to avoid oversubscription in parallel runs
    for env_var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        if env_var not in os.environ:
            os.environ[env_var] = "1"
    
    # 2. GPU Memory Management
    # Disable eager preallocation to allow multiple workers to share VRAM efficiently
    if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    
    # 3. Refined XLA Flags
    if "XLA_FLAGS" not in os.environ:
        # --xla_cpu_multi_thread_eigen=true enables multi-threading within a single JITed call on CPU
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true"

    # 4. Multi-backend support for jax.debug.callback
    # Even on GPU nodes, we need the CPU backend for callbacks.
    current_platforms = os.environ.get("JAX_PLATFORMS", "")
    if not current_platforms:
        # If not set, JAX defaults to all. We'll leave it to JAX.
        pass
    elif "cpu" not in current_platforms.lower():
        # Forcefully add cpu if it's missing (e.g. if it was just "cuda")
        os.environ["JAX_PLATFORMS"] = f"{current_platforms},cpu"

def detect_platform() -> str:
    """Detects the most appropriate JAX platform (gpu or cpu)."""
    # 1. Check for explicit platform override via env var
    # We check JAX_PLATFORMS (plural) as it's the standard JAX control
    env_platform = os.environ.get("JAX_PLATFORMS", "").lower()
    if env_platform:
        if "cuda" in env_platform or "gpu" in env_platform:
            return "gpu"
        if "cpu" in env_platform:
            return "cpu"

    # 2. Check project-specific manual override
    if "JAX_PLATFORM_NAME" in os.environ:
        return os.environ["JAX_PLATFORM_NAME"].lower()
    
    # 3. Check for NVIDIA GPUs
    try:
        res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=2)
        if res.returncode == 0 and len(res.stdout.strip()) > 0:
            return "gpu"
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    
    # 4. Fallback to JAX device detection
    try:
        import jax
        if any(d.platform == 'gpu' for d in jax.devices()):
            return "gpu"
    except:
        pass
        
    return "cpu"

def initialize_jax():
    """
    Centralized JAX initialization.
    Respects environment variables for configuration and auto-detects hardware.
    """
    # Ensure environment is set up BEFORE JAX starts
    setup_jax_environment()
    
    # NOW we can safely import jax
    import jax

    # Enable x64 if requested (default True for this project)
    enable_x64 = os.environ.get("JAX_ENABLE_X64", "True").lower() == "true"
    jax.config.update("jax_enable_x64", enable_x64)
    
    # Robust Platform selection
    platform = detect_platform()
    
    # 4. Enable Compilation Cache for faster startup
    cache_root = os.environ.get("JAX_COMPILATION_CACHE_DIR", os.path.join(os.getcwd(), "__jax_cache__"))
    # Use platform-specific subdirs to avoid collisions
    cache_dir = os.path.join(cache_root, platform)
    os.makedirs(cache_dir, exist_ok=True)
    
    cache_enabled = False
    try:
        # Modern JAX configuration
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        # Try both common names for the enable flag
        for flag in ["jax_compilation_cache_enabled", "jax_enable_compilation_cache"]:
            try:
                jax.config.update(flag, True)
                cache_enabled = True
            except (AttributeError, KeyError):
                continue
    except Exception as e:
        print(f"  [JAX] Warning: Could not enable compilation cache: {e}")
    
    print(f"  [HyTOM] Backend: {platform.upper()} | x64: {enable_x64} | Cache: {'Enabled' if cache_enabled else 'Disabled'}")

def get_optimal_workers(cores_per_worker: int = 1) -> int:
    """
    Determines the optimal number of workers for parallel execution.
    """
    # Allow manual override
    if "NUM_WORKERS" in os.environ:
        return int(os.environ["NUM_WORKERS"])

    platform = detect_platform()
    
    if platform == "gpu":
        try:
            res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=2)
            if res.returncode == 0:
                gpu_lines = [l for l in res.stdout.strip().split('\n') if l]
                return max(1, len(gpu_lines))
        except:
            pass
        
        # Fallback to jax count
        try:
            import jax
            return max(1, jax.device_count(platform))
        except:
            return 1
    else:
        total_cores = multiprocessing.cpu_count()
        # physical_cores = min(total_cores, 64)
        return max(1, total_cores // cores_per_worker)

# --- JAX Optimization Utilities ---

def vmap_grad(fun: Callable, argnums: Union[int, Sequence[int]] = 0):
    """
    Vectorized gradient of a scalar function.
    Automatically applies vmap to the gradient of the function.
    """
    import jax
    return jax.vmap(jax.grad(fun, argnums=argnums))

def softplus_inv(x: Any):
    """
    Inverse of the softplus function.
    Useful for initializing parameters that should be positive.
    """
    import jax.numpy as jnp
    return jnp.log(jnp.exp(x) - 1.0)

def robust_vmap(fun: Callable, in_axes: Any = 0, out_axes: Any = 0):
    """
    A robust vmap wrapper that handles optional batching.
    If the input has no batch dimension, it calls the function directly.
    """
    import jax
    import jax.numpy as jnp
    
    vmapped_fun = jax.vmap(fun, in_axes=in_axes, out_axes=out_axes)
    
    def wrapper(*args, **kwargs):
        # Check if first arg has a batch dimension
        # This is a heuristic, may need refinement
        if args and hasattr(args[0], 'ndim') and args[0].ndim > 1:
            return vmapped_fun(*args, **kwargs)
        return fun(*args, **kwargs)
    
    return wrapper
