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
Characterize the mechanical behavior of a BCC unit cell:
```bash
python workflows/01_Generate_Data.py --lattice bcc --samples 10
```

### Step 2: Train the PINN Surrogate
Train a physics-informed neural network to learn the lattice's energy potential:
```bash
python workflows/02_Train_Surrogate.py --epochs 1000
```

### Step 3: Run Multiscale Optimization
Execute the design loop to optimize a 3D structural beam:
```bash
python workflows/03_Run_Optimization.py --config configs/mbb_beam.yaml
```

---

## 4. Visualization

HyTOM results are exported in the scientific **VTU** format.
-   **ParaView**: Open the `.vtu` files in `results/` for advanced post-processing.
-   **Integrated**: View optimized topologies directly in Python using our PyVista-based viewer:
    ```bash
    python -m hytom.utils.visualize --file results/optimized_beam.vtu
    ```

---

## 5. Next Steps
-   **Deep Dive**: Explore the [Theoretical Foundations](02_material_models.md) of HyTOM.
-   **Tutorials**: Follow the step-by-step [Homogenization Tutorial](tutorials/01_homogenization.md).
-   **API**: Browse the [Technical API Reference](api.md).
