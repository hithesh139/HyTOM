# Tutorial 03: Running Topology Optimization

This tutorial covers the final stage of the HyTOM workflow: using a trained neural surrogate to design optimal macroscopic structures with local unit-cell metamaterials.

## 1. Setting Up the Global Problem
HyTOM uses structured configuration classes to define your design problem, material surrogate, and solver parameters.

### Problem Configuration
You can define domain dimensions, mesh discretization, boundary conditions, and loads using `ProblemConfig` or presets in `problems/problems.py`:
```python
from hytom.macroscale.config import ProblemConfig

problem_cfg = ProblemConfig(
    name="MBB_BEAM",
    lx=600.0, ly=100.0, lz=100.0,   # Dimensions in mm
    nx=60, ny=10, nz=5,            # FEA discretization
    load_mag=-100.0                # Applied load in N
)
```


## 2. Defining Optimization Parameters
Specify the target material, volume constraints, and solver settings in the config objects.

### Step 1: Material Config
Point to your trained PINN surrogate from Tutorial 02:
```python
from hytom.macroscale.config import NeuralMaterialConfig

mat_cfg = NeuralMaterialConfig(
    nn_model_dir="TPU70A/bcc_25/neural_surrogate_model"
)
```

### Step 2: Optimization Config
Set target volume fraction, filter radius, optimizer type, and load stepping:
```python
from hytom.macroscale.config import NeuralOptimizationConfig

opt_cfg = NeuralOptimizationConfig(
    target_vol=0.5,
    filter_radius=20.0,
    optimizer_type="MMA",       # "MMA" or "OC"
    lattice_type="GRADED",
    n_load_steps_baseline=5,
    n_load_steps_opt=10,
    n_load_steps_verify=10
)
```

## 3. Running the Optimization Loop
HyTOM executes a multi-phase optimization via `NeuralApp`:
- **Phase 1**: Solves a solid baseline to initialize the displacement and stress fields.
- **Phase 2**: Iteratively updates local lattice volume fractions using adjoint sensitivity analysis to meet the compliance target.
- **Phase 3**: Verifies the final heterogeneous design under full load.

### Execution
[`examples/quickstart.py`](https://github.com/hithesh139/HyTOM/blob/main/examples/quickstart.py) wires these pieces
together (problem setup, `FEAModel`, `NeuralHyperelasticSolver`, `LatticeMapper`, `DensityFilter`, `NeuralApp`):
```bash
python examples/quickstart.py --full --nn-model-dir TPU70A/bcc_25/neural_surrogate_model
```

Results (including `.vtu` files and convergence logs) will be saved to the output directory (`RESULTS/quickstart/` by default).

## 4. Visualizing Results
The optimization output consists of 3D density fields, displacement vectors, and stress fields.

### Visualizing with PyVista
HyTOM outputs standard VTU files ready for post-processing:
```python
import pyvista as pv

mesh = pv.read("RESULTS/quickstart/opt_step_02_it_final.vtu")
mesh.plot(scalars="rho", show_edges=True, cmap="viridis")
```
You can also open `.vtu` files directly in **ParaView** to inspect Von Mises stress, principal strains, or apply the **Warp By Vector** filter.

---

## 🎉 Congratulations!
You have successfully completed a full multiscale design cycle with HyTOM.

