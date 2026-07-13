# 5. Neural Topology Optimization

The macroscale module (`src/hytom/macroscale/`) is the central orchestrator of the multiscale design loop. It integrates the neural surrogates into a global structural optimization framework accelerated by JAX.

---

## 1. Global Equilibrium Solver: `NeuralHyperelasticSolver`

At the heart of the optimization is the nonlinear displacement solver. HyTOM finds the structural equilibrium by minimizing the **Total Potential Energy ($\Pi_{total}$)**:

$$ \Pi_{total}(\mathbf{u}) = \sum_{e} \Psi_{neural}(\mathbf{u}_e, \rho_e) - \mathbf{f}_{ext} \cdot \mathbf{u} $$

Where $\Psi_{neural}$ is the energy density queried directly from the **PINN Surrogate**.

### 1.1 Multi-Device Scalability
HyTOM is designed for high-resolution 3D domains. It utilizes **JAX Sharding** to distribute the FEA mesh across multiple GPUs/TPUs. By partitioning the element connectivity and deformation gradients, we can solve structures with millions of degrees of freedom in parallel.

---

## 2. Physics-Based Stability Guardrails

Neural networks can occasionally extrapolate poorly under extreme deformations. To ensure the macroscale solver remains robust, HyTOM implements several critical guardrails:

### 2.1 Adaptive J-Barrier
To prevent element inversion (where the Jacobian $J < 0$), we introduce an adaptive barrier term to the strain energy:
- **Barrier Logic**: As an element approaches collapse ($J \to 0$), the energy potential spikes exponentially.
- **Adaptive Weighting**: The strength of the barrier is automatically scaled based on the current load magnitude, preventing numerical instability during high-load optimization steps.

### 2.2 Zero-Strain "Ghost" Corrections
To ensure the structure is perfectly stress-free at the reference state, the solver computes the neural network's "ghost" energy and stress at $\mathbf{E}=0$ and subtracts them from the total potential. This guarantees that internal forces are zero when no external loads are applied.

---

## 3. Design Optimization: MMA & OC

HyTOM supports two primary optimization algorithms for updating the macroscopic density field $\rho$:

-   **Optimality Criteria (OC)**: A fast, bisection-based method ideal for compliance minimization with a single volume constraint.
-   **Method of Moving Asymptotes (MMA)**: An advanced, gradient-based optimizer (via `nlopt`) that handles complex constraints and large design spaces more robustly.

### 3.1 Adjoint Sensitivity Analysis
The sensitivities (gradients) of the objective function are computed using the **Adjoint Method**. Because our JAX solvers are fully differentiable, we can compute the exact gradient of the total potential energy with respect to the design variables using `jax.grad`.

---

## 4. Visualization & Post-Processing

The optimization results are exported as high-fidelity **VTU** files. These files contain the optimized density field, displacement vectors, and stress maps (Von Mises, Principal Stresses), which can be visualized in ParaView or using our integrated **PyVista**-based rendering suite.
