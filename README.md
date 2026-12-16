# HyTOM: Hyperelastic Topology Optimization for Metamaterials

**HyTOM** is a high-performance nonlinear multiscale topology optimization framework. By integrating **JAX-accelerated Finite Element Analysis (FEA)** with **Physics-Informed Neural Surrogate Models (PINNs)**, HyTOM enables the design of complex, large-scale structures optimized for extreme deformations and high-fidelity lattice architectures.

---

## 🚀 Key Features

- **JAX-Powered Performance**: Leverage XLA compilation and automatic differentiation for lightning-fast sensitivity analysis and gradient-based optimization.
- **Multiscale Design Engine**: Orchestrate complex design cycles that simultaneously optimize macroscopic topology and microscopic lattice architectures.
- **Physics-Informed Neural Surrogates (PINNs)**: Accelerate property evaluation using neural networks that predict Strain Energy Density ($\Psi$) and derive Stress ($S$) analytically via autodiff.
- **Advanced Stability & Guardrails**: Integrated **Adaptive J-Barrier** systems and **Zero-Strain "Ghost" Corrections** ensure stable convergence even under extreme mesh distortions.
- **Multi-Device Scalability**: Seamlessly scale simulations across multiple GPUs/TPUs using JAX's advanced sharding and parallelization primitives.
- **Integrated Visualization Suite**: Generate high-fidelity 3D renderings and stress maps directly using the integrated **PyVista** and **Trame** pipelines.

---

## 📊 System Architecture

### Multiscale Optimization Flow

HyTOM utilizes a multi-phase design approach, transitioning from a solid structural baseline to a fully optimized multiscale metamaterial architecture.

```mermaid
graph TD
    %% Node Definitions
    START["Start Optimization"]
    PH1["Phase 1: Solid Baseline"]
    PH2["Phase 2: Multiscale Loop"]
    STEP{"Load Step 1 to N"}
    SOLVE["Solve: Neural Solver"]
    SENS["Adjoint Sensitivity Analysis"]
    UPDATE["Density Update: MMA/OC"]
    CONV{"Converged?"}
    LAST{"Last Load Step?"}
    EXPORT["Export: VTU & Scientific Visuals"]
    END["End"]

    %% Flow Connections
    START --> PH1
    PH1   --> PH2
    PH2   --> STEP
    STEP  --> SOLVE
    SOLVE --> SENS
    SENS  --> UPDATE
    UPDATE --> CONV
    CONV   -- No  --> SOLVE
    CONV   -- Yes --> LAST
    LAST   -- No  --> STEP
    LAST   -- Yes --> EXPORT
    EXPORT --> END
```

---

## ⚡ Neural Surrogate Pipeline

The surrogate pipeline transforms expensive unit-cell homogenization data into fast, differentiable material models.

### PINN Prediction Logic

Our PINNs learn the underlying energy potential of a lattice architecture. By deriving the stress tensor via automatic differentiation, we ensure that the surrogate remains strictly consistent with the laws of hyperelasticity.

```mermaid
graph LR
    %% Node Definitions
    E["Strain Tensor E"]
    VF["Volume Fraction vf"]
    MLP["HyperElasticMLP (Softplus)"]
    PSI["Strain Energy Potential Psi"]
    AD["JAX Auto-Diff"]
    S["2nd Piola-Kirchhoff Stress S"]
    STIFF["Tangent Stiffness Matrix"]

    %% Logic Connections
    E    --> MLP
    VF   --> MLP
    MLP  --> PSI
    PSI  --> AD
    AD   --> S
    S    --> STIFF
```

---

## 📁 Project Structure

```text
HyTOM/
├── src/hytom/          # Core High-Performance Package
│   ├── macroscale/     # Nonlinear FEA, Adjoint Solvers, and Optimizers
│   ├── microscale/     # PBC Homogenization and Unit-Cell Analysis
│   ├── neural/         # PINN Architectures and Surrogate Pipelines
│   ├── geometry/       # Lattice Generation and SDF Kernels
│   └── material/       # Hyperelastic Material Registry (Ogden, Neo-Hookean)
├── problems/           # Benchmark and multimodal problem definitions (YAML + BCs)
├── examples/           # Runnable quick start and a small bundled demo surrogate
├── scripts/            # Utilities (e.g. rebuilding the demo surrogate)
├── tests/              # Comprehensive Pytest Suite
└── docs/               # Technical Documentation and Tutorials
```

---

## 🛠 Installation & Quick Start

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/hithesh139/HyTOM.git
    cd HyTOM
    ```

2.  **Install** (Python 3.10+). The default install is CPU-only and has no visualization dependencies:
    ```bash
    pip install -e .            # core: CPU JAX, FEA, homogenization, surrogates, optimization
    pip install -e ".[cuda]"    # + NVIDIA GPU support (CUDA 12)
    pip install -e ".[viz]"     # + PyVista/Trame: surface smoothing, .ply export, 3D plots
    pip install -e ".[amg]"     # + pyamg, for the solver="amg" homogenization option
    pip install -e ".[all,dev]" # everything, plus test and lint tools
    ```
    Or use the Conda helper, which adds the CUDA extra when it finds an NVIDIA GPU:
    ```bash
    ./setup_env.sh
    conda activate HyTOM
    ```

3.  **Run Optimization**:
    Run a small multiscale MBB beam optimization with the bundled demo surrogate (about a minute on a laptop CPU):
    ```bash
    python examples/quickstart.py
    ```
    Results (VTU files, logs, convergence plot) go to `RESULTS/quickstart/`. Use `--full` for the full-size
    benchmark beam, and `--nn-model-dir` to point at your own trained surrogate.

    > The bundled model in `examples/models/demo_neohookean` is fitted to an analytic Neo-Hookean lattice law,
    > not to micro-FEA data, so it is for trying the pipeline, not for reproducing published results.
    > Rebuild it with `python scripts/make_demo_surrogate.py`.

---

## 🔍 Verification & Testing

HyTOM includes comprehensive verification suites. Run the test suite to verify the physics and optimization kernels:

```bash
pytest -v                 # full suite
pytest -v -m "not slow"   # skip the end-to-end quick start run
```


---

## 📄 License & Attribution

This project is licensed under the **MIT License**. 
