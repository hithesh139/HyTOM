# Tutorial 01: Generating Homogenization Data

This tutorial covers the first stage of the HyTOM workflow: building a high-fidelity dataset that maps a lattice's microscopic behavior to macroscopic energy and stress.

## 1. Defining the Unit Cell
First, choose a lattice type (e.g., `bcc`, `octet`, `diamond`) and resolution. High-resolution meshes (e.g., 25^3, 30^3, or 40^3 voxels) capture more detail and smooth strut interfaces.

### Configuration via Python API
You can set up the unit cell and voxel mesh using `hytom.geometry`:
```python
from hytom.geometry.mesh import LatticeMesher

# Generate high-resolution voxel mesh
mesher = LatticeMesher(domain_size=20.0)
points, cells = mesher.generate_voxel_mesh(
    nx=1, ny=1, nz=1,
    resolution=25,
    lattice_type="bcc",
    thickness=0.25
)
```

## 2. Running Micro-FEA Simulations
Generating a dataset involves multiaxial load steps across 9D deformation space. HyTOM applies **Periodic Boundary Conditions (PBCs)** and solves for the internal energy field:

```python
from hytom.microscale.homogenization import VoxelHomogenization

homogenizer = VoxelHomogenization(
    nodes=points, 
    connectivity=cells, 
    solver="amg"
)
results = homogenizer.run_multiaxial_sampling(n_samples=50)
```


You can also run the full pipeline interactively using [`workflows/01_Lattice_Homogenization.ipynb`](https://github.com/hithesh139/HyTOM/blob/main/workflows/01_Lattice_Homogenization.ipynb).

The raw outputs will be saved to your configured output directory, such as `TPU70A/bcc_25/homogenization_data/raw_data/`.

## 3. Post-Processing & Cleaning
Raw simulations can contain numerical artifacts, plateaus, or non-converged load steps. We clean and filter the data using `DataProcessor`:

```python
from hytom.microscale.processing import DataProcessor

processor = DataProcessor(
    data_dir="TPU70A/bcc_25/homogenization_data/raw_data",
    mesh_dir="TPU70A/bcc_25/meshes",
    output_base_dir="TPU70A/bcc_25/homogenization_data/processed_data"
)
processor.process_data()
processor.clean_data(method="iqr", threshold=2.0)
processor.save_data("training_data.npz")
```

This will:
1.  **Filter Outliers**: Discard non-physical energy spikes using mode-aware IQR filtering.
2.  **Normalize Data**: Scale strain, energy ($\Psi$), and 2nd Piola-Kirchhoff stress ($S$) variables.
3.  **Generate Training Pairs**: Save processed $(\mathbf{E}, v_f) \to \Psi, \mathbf{S}$ pairs into `training_data.npz` for training.

---

## 🚀 Next Steps
Once your `training_data.npz` is ready, proceed to [Tutorial 02: Training the Neural Surrogate](02_training.md).

