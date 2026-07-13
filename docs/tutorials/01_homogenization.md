# Tutorial 01: Generating Homogenization Data

This tutorial covers the first stage of the HyTOM workflow: building a high-fidelity dataset that maps a lattice's microscopic behavior to macroscopic energy and stress.

## 1. Defining the Unit Cell
First, choose a lattice type (e.g., `bcc`, `octet`, `diamond`) and resolution. High-resolution meshes (e.g., 30^3 or 40^3 voxels) capture more detail but require more computational time.

### Configuration
Update the parameters in `workflows/homogenization_data.py`:
```python
lattice_type = "bcc"
resolution = 25  # (25x25x25 voxel grid)
pitch = 20.0
```

## 2. Running Micro-FEA Simulations
Generating a dataset involves thousands of multiaxial load steps. HyTOM applies **Periodic Boundary Conditions (PBCs)** and solves for the internal energy field.

### Execution
Run the data generation script:
```bash
python workflows/homogenization_data.py --lattice bcc --res 25 --n_samples 50
```

The output will be saved to `results/homogenization_data/raw_data/bcc_25/`.

## 3. Post-Processing & Cleaning
Raw simulations can contain numerical artifacts or divergent load steps. We must "clean" the data before training the neural surrogate.

### Execution
Run the processing script:
```bash
python workflows/process_homogenization_data.py --lattice bcc --res 25
```

This will:
1.  **Filter Outliers**: Discard non-converged load steps.
2.  **Normalize Data**: Scale strain, energy, and stress variables.
3.  **Generate Training Pairs**: Save processed $(\mathbf{E}, v_f) \to \Psi$ pairs into a `.npz` file for training.

---

## 🚀 Next Steps
Once your `training_data.npz` is ready, proceed to [Tutorial 02: Training the Neural Surrogate](02_training.md).
