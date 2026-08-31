# HyTOM: Hybrid Topology Optimization for Metamaterials

Welcome to **HyTOM**, a state-of-the-art framework for nonlinear multiscale topology optimization. 

HyTOM bridges the gap between macroscopic structural design and microscopic lattice architecture generation. By integrating **JAX-accelerated Finite Element Analysis (FEA)** with **Physics-Informed Neural Surrogate Models (PINNs)**, HyTOM enables the design of complex, large-scale structures optimized for extreme deformations.

---

## ⚡ Core Capabilities

- **Multiscale Design**: Seamlessly optimize global topology and local lattice architectures simultaneously.
- **PINN Surrogates**: Accomplish millisecond property evaluation using neural networks that strictly adhere to hyperelastic potentials.
- **XLA-Accelerated Backend**: Leverage GPU/TPU hardware acceleration and automatic differentiation for exact sensitivity analysis.
- **Advanced Nonlinear Physics**: Built-in support for complex hyperelastic constitutive laws including Neo-Hookean and Ogden formulations.
- **Differentiable Solvers**: Entire equilibrium solvers are differentiable, enabling advanced gradient-based design optimizations.

---

## 🌊 Optimization Workflow

HyTOM utilizes an orchestrated multi-phase approach to design structures efficiently, moving from a solid baseline to a high-fidelity multiscale metamaterial.

```mermaid
graph TD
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

## 📖 Documentation Roadmap

1.  **[Geometry & Lattices](geometry_and_lattices.md)**: Generate and mesh complex 3D lattice topologies.
2.  **[Material Models](material_models.md)**: Define hyperelastic constitutive laws and specify formulations.
3.  **[Data Cleaning](data_cleaning.md)**: Process and normalize homogenization data for training.
4.  **[Microscale Analysis](microscale_homogenization.md)**: Compute bulk properties from RVE simulations.
5.  **[Neural Surrogates](neural_surrogates.md)**: Train and verify PINN surrogates.
6.  **[Macroscale Optimization](macroscale_optimization.md)**: Run the physics-aware topology optimization.



---

## 🔗 Project Links

*   **Source Code**: [GitHub - hithesh139/HyTOM](https://github.com/hithesh139/HyTOM)
*   **API Reference**: [Auto-generated Technical Documentation](api.md)
*   **Scientific References**: [Academic Citations](references.md)
