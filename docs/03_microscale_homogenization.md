# 3. Microscale Homogenization

The microscale module (`src/hytom/microscale/`) is responsible for characterizing the mechanical response of Representative Volume Elements (RVEs)—the repeating 3D unit cells of our lattice architectures.

---

## ⚡ Homogenization Physics

HyTOM characterizes a lattice by applying a prescribed **Macroscopic Deformation Gradient ($F_{macro}$)** to the RVE boundaries. The internal nodes then relax to minimize the total strain energy, subject to **Periodic Boundary Conditions (PBCs)**.

### 2.1 Periodic Boundary Mapping
To enforce periodicity efficiently, HyTOM "ties" corresponding boundary nodes together. This reduces the number of Degrees of Freedom (DOFs) while ensuring that opposite faces of the unit cell deform identically.

```mermaid
graph LR
    %% Node Definitions
    GRID["Structured Voxel Grid"]
    KD["KDTree Search (Spatial Matching)"]
    MAP["Periodic Node Mapping"]
    DSU["Disjoint Set Union (DSU)"]
    DOFS["Active Degrees of Freedom"]

    %% Flow Connections
    GRID --> KD
    KD   --> MAP
    MAP  --> DSU
    DSU  --> DOFS
```

---

## 2. JAX-Accelerated Solvers

HyTOM supports multiple high-performance solver backends, each optimized for specific mesh resolutions and material behaviors.

### 2.1 Backend Options
-   **`jaxopt_lbfgs`**: A memory-efficient first-order solver. Ideal for rapid prototyping and moderate mesh sizes.
-   **`Newton-AMG` (Algebraic Multigrid)**: Our primary high-resolution solver. It utilizes a Newton-Raphson scheme with an AMG preconditioner, allowing for near-linear scaling even with millions of unknowns.
-   **`Optimistix-CG`**: A nonlinear Conjugate Gradient solver, providing a robust fallback for extremely stiff lattice topologies.

### 2.2 Stress Extraction via Autodiff
Once equilibrium is found, the macroscopic 1st Piola-Kirchhoff stress ($\mathbf{P}$) is computed directly via **Automatic Differentiation**:

$$ \mathbf{P} = \frac{1}{V_0} \frac{\partial \Pi(\mathbf{w}^*, F_{macro})}{\partial F_{macro}} = \text{jax.grad}(\Pi)(\mathbf{w}^*, F_{macro}) $$

This ensures that the extracted homogenized stress is mathematically exact and perfectly consistent with the microscopic energy landscape.

---

## 3. Data Generation Pipeline

To train the neural surrogates, HyTOM samples the RVE's response across a comprehensive 9D strain space.

### 3.1 Sampling Strategies
-   **Standard Modes**: Pure tension, compression, and simple shear paths to establish baseline behavior.
-   **Latin Hypercube Sampling (LHS)**: A space-filling technique used to generate random, multi-axial deformation modes, ensuring that the neural network learns the full anisotropic character of the lattice.

### 3.2 Load-Path Scanning (`solve_path_scan`)
For complex, path-dependent simulations, HyTOM utilizes `jax.lax.scan`. This compiles the entire loading sequence into a single XLA kernel, enabling the characterization of hundreds of RVE samples in seconds.
