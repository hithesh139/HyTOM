# 6. Abaqus Validation

To ensure the physical fidelity of our JAX-accelerated kernels, HyTOM includes a comprehensive validation suite for cross-verifying homogenization results against **Abaqus Standard**.

## 1. Overview

The validation workflow involves generating identical lattice geometries and deformation paths in both HyTOM and Abaqus, then comparing the resulting homogenized stress-strain curves and energy landscapes.

### Why Validate?
- **Physics Consistency**: Verify that JAX `grad` correctly captures the macroscopic stress gradients.
- **Formulation Accuracy**: Ensure `log_strain` and `abaqus_standard` implementations match commercial standards.
- **Solver Convergence**: Compare the stability of JAX-based optimization against Abaqus's Newton-Raphson scheme.

## 2. Directory Structure: `abaqus_validation/`

The `abaqus_validation/` directory contains the necessary tools for this process:
- `generate_abaqus_input.py`: Script to generate `.inp` files for Abaqus from HyTOM voxel meshes.
- `extract_abaqus_results.py`: Post-processing script to parse `.odb` or `.dat` files.
- `compare_homogenization.py`: Final comparison script that plots JAX vs. Abaqus results.

## 3. Running a Validation Study

### Step 1: Generate Abaqus Inputs
First, use the generation script to create a set of Abaqus input files for various deformation modes (Uniaxial, Shear, etc.).
```bash
python abaqus_validation/generate_abaqus_input.py --lattice bcc --vf 0.25
```

### Step 2: Run Abaqus
Run the generated `.inp` files using your local Abaqus installation:
```bash
abaqus job=bcc_uniaxial_X input=bcc_uniaxial_X.inp double cpus=4
```

### Step 3: Extract and Compare
Once the Abaqus jobs are complete, extract the homogenized stresses and compare them with the results from `VoxelHomogenization`:
```bash
python abaqus_validation/compare_homogenization.py --results_dir results/abaqus_comparison
```

## 4. Key Metrics for Comparison

We typically monitor three primary metrics during validation:
1. **Stress Error (MSE)**: The mean squared error between the JAX-predicted PK1 stress tensor and the Abaqus-homogenized stress.
2. **Energy Consistency**: Verification that $\Psi$ matches the integral of the stress-strain curve.
3. **Jacobian Stability**: Comparison of local vs. global volume changes ($J$) under extreme compression.

> [!TIP]
> For compressible lattices, ensure you use the `log_strain` formulation in HyTOM when comparing against Abaqus tests that utilize logarithmic strain energy densities.
