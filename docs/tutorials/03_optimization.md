# Tutorial 03: Running Topology Optimization

This tutorial covers the final stage of the HyTOM workflow: using a trained neural surrogate to design optimal macroscopic structures with local unit-cell metamaterials.

## 1. Setting Up the Global Problem
HyTOM uses a structured approach to define your design problem, load cases, and boundary conditions.

### Configuration
Open `workflows/run_optimization.py` and set your domain size and discretization:
```python
LX, LY, LZ = 600.0, 100.0, 40.0  # Dimensions in mm
NELX, NELY, NELZ = 30, 5, 2      # FEA elements
```

## 2. Defining Optimization Parameters
You can specify the target material, volume constraints, and solver settings in the `config` objects.

### Step 1: Material Config
Point to your trained PINN surrogate from Tutorial 02:
```python
mat_cfg = NeuralMaterialConfig(nn_model_dir="results/neural_surrogate_model/bcc_25")
```

### Step 2: Optimization Config
Set target volume and filtering radius:
```python
opt_cfg = OptimizationConfig(
    target_vol=0.5,
    filter_radius=60.0,
    n_load_steps=5
)
```

## 3. Running the Optimization Loop
HyTOM executes a multi-phase optimization:
- **Phase 1**: Solves a solid baseline to initialize the stress field.
- **Phase 2**: Iteratively updates local lattice volume fractions to meet the compliance target.

### Execution
Run the optimization script:
```bash
python workflows/run_optimization.py
```

Results (including `.vtu` files and logs) will be saved to `HyTOM_Results/bcc_25/mbb_beam/`.

## 4. Visualizing Results
The optimization output consists of 3D density fields and displacement vectors.

### Visualizing with PyVista
HyTOM has built-in visualization support using **PyVista**. At the end of the `run_optimization.py` script:
```python
mesh = pv.read("HyTOM_Results/bcc_25/mbb_beam/phase2_last_step.vtu")
mesh.plot(scalars="rho", show_edges=True)
```
You can also open the `.vtu` files directly in **ParaView** to inspect stress, strain, or apply the "Warp By Vector" filter to see the deformed structure.

---

## 🎉 Congratulations!
You have successfully completed a full multiscale design cycle with HyTOM.
