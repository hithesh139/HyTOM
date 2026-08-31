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

Alternatively, for a lightweight installation via pip:
```bash
pip install -e .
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
Characterize the mechanical behavior of a unit cell (e.g. BCC lattice) using `workflows/01_Lattice_Homogenization.ipynb` or via Python:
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
homogenizer = VoxelHomogenization(nodes=points, connectivity=cells, solver="amg")
```


### Step 2: Train the PINN Surrogate
Train a physics-informed neural network to learn the lattice's energy potential:
```bash
python workflows/train_pinn_surrogates.py --lattice bcc_25 --epochs 1000
```
Or interactively using `workflows/02_Surrogate_Training.ipynb`.

### Step 3: Run Multiscale Optimization
Execute the design loop to optimize a 3D structural problem:
```bash
python workflows/neural_topopt.py
```
Or interactively using `workflows/03_Topology_Optimization.ipynb`.

---

## 4. Visualization

HyTOM results are exported in the scientific **VTU** format.
-   **ParaView**: Open the `.vtu` files in `results/` for advanced post-processing.
-   **Integrated Python (PyVista)**: View optimized topologies directly using PyVista:
    ```python
    import pyvista as pv
    mesh = pv.read("HyTOM_Results/phase2_last_step.vtu")
    mesh.plot(scalars="rho", show_edges=True)
    ```

---

## 5. Next Steps
-   **Deep Dive**: Explore the [Theoretical Foundations](material_models.md) of HyTOM.
-   **Tutorials**: Follow the step-by-step [Homogenization Tutorial](tutorials/01_homogenization.md).
-   **API**: Browse the [Technical API Reference](api.md).


