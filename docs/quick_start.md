# Quick Start Guide

This guide provides a streamlined path to installing **HyTOM** and executing your first multiscale optimization in under 10 minutes.

---

## 1. Installation

### 1.1 Clone the Repository
```bash
git clone https://github.com/hithesh139/HyTOM.git
cd HyTOM
```

### 1.2 Environment Setup
We recommend using **Conda** to manage the high-performance JAX and CUDA dependencies. Use the provided setup script to initialize the environment:

```bash
chmod +x setup_env.sh
./setup_env.sh
conda activate HyTOM
```

Alternatively, install with pip (Python 3.10+). The default install is CPU-only:
```bash
pip install -e .            # core, CPU
pip install -e ".[cuda]"    # + NVIDIA GPU support (CUDA 12)
pip install -e ".[viz]"     # + PyVista/Trame for smoothing, .ply export and 3D plots
pip install -e ".[amg]"     # + pyamg for the solver="amg" homogenization option
```

---

## 2. Hardware Verification

HyTOM is optimized for GPU/TPU acceleration. Run the following diagnostic to ensure JAX is correctly interfaced with your hardware:

```bash
python -c "import jax; print(f'JAX Version: {jax.__version__}'); print(f'Devices: {jax.devices()}')"
```

---

## 3. Your First Design Cycle

The HyTOM workflow consists of three primary stages: data generation, surrogate training, and structural optimization.

### Step 1: Characterize a Lattice (Homogenization)
Characterize the mechanical behavior of a unit cell (e.g. BCC lattice) via Python:
```python
from hytom.geometry.mesh import LatticeMesher
from hytom.microscale.homogenization import VoxelHomogenization

# Generate voxel mesh and solve homogenization
mesher = LatticeMesher(domain_size=20.0)
points, cells = mesher.generate_voxel_mesh(
    nx=1, ny=1, nz=1, 
    resolution=25, 
    lattice_type="bcc", 
    thickness=0.25
)
homogenizer = VoxelHomogenization(nodes=points, connectivity=cells, solver="amg")  # needs the [amg] extra
```


### Step 2: Train the PINN Surrogate
Train a physics-informed neural network to learn the lattice's energy potential, as shown in
[Tutorial 02](tutorials/02_training.md). To try the pipeline without homogenization data, use the bundled demo
surrogate in `examples/models/demo_neohookean` (rebuild it with `python scripts/make_demo_surrogate.py`).

### Step 3: Run Multiscale Optimization
Execute the design loop to optimize a 3D structural problem:
```bash
python examples/quickstart.py                       # small beam, demo surrogate
python examples/quickstart.py --full --nn-model-dir path/to/neural_surrogate_model
```

---

## 4. Visualization

HyTOM results are exported in the scientific **VTU** format.
-   **ParaView**: Open the `.vtu` files in `RESULTS/quickstart/` for advanced post-processing.
-   **Integrated Python (PyVista, `[viz]` extra)**: View optimized topologies directly using PyVista:
    ```python
    import pyvista as pv
    mesh = pv.read("RESULTS/quickstart/opt_step_02_it_final.vtu")
    mesh.plot(scalars="rho", show_edges=True)
    ```

---

## 5. Next Steps
-   **Deep Dive**: Explore the [Theoretical Foundations](material_models.md) of HyTOM.
-   **Tutorials**: Follow the step-by-step [Homogenization Tutorial](tutorials/01_homogenization.md).
-   **API**: Browse the [Technical API Reference](api.md).


