# Benchmarking and Performance

HyTOM is designed for high-performance multiscale structural design. This page documents the performance of the core solvers and the benchmark problem configurations.

## 1. Homogenization Solver Comparison

We compare the performance of two primary solvers in the `microscale` homogenization module:

1.  **JAX-LBFGS (`jaxopt_lbfgs`)**: A traditional, first-order quasi-Newton method that is highly robust but scales poorly with mesh resolution.
2.  **Newton-AMG (`amg`)**: A high-performance Newton-Raphson scheme with an **Algebraic Multigrid (AMG)** preconditioner. This is the preferred solver for high-resolution voxel meshes.

### Performance Results (Example: 25^3 Voxel Mesh)

| Solver Type | Time per Step (s) | Relative Speedup |
| :--- | :--- | :--- |
| **JAX-LBFGS** | ~7.50s | 1.0x (Baseline) |
| **Newton-AMG** | ~0.45s | **~16.7x** |

---

## 2. Standard Benchmark Problems

HyTOM provides standardized 3D benchmark problems defined in `problems/benchmark/benchmark.yaml`:

- **MBB Beam**: 3D Messerschmitt-Bölkow-Blohm beam ($600 \times 100 \times 100\text{ mm}$) with half-symmetry support and center load.
- **Cantilever (Bottom Line & Center Point)**: 3D cantilevered beam ($300 \times 100 \times 100\text{ mm}$) clamped at the left face with distributed or concentrated tip loading.
- **L-Bracket**: 3D L-shaped domain ($1000 \times 1000 \times 400\text{ mm}$) clamped at the top face with shear loading on the right edge.

Load and solve any standard benchmark directly via `problems.problems.get_problem_setup`:
```python
from problems.problems import get_problem_setup

fea, problem_dict = get_problem_setup(
    problem_name="MBB_BEAM",
    nelx=30, nely=5, nelz=5
)
```

---

## 3. Why Newton-AMG?

Classical second-order solvers like Newton-Raphson require solving a linear system $\mathbf{K} \Delta \mathbf{u} = \mathbf{r}$ at every iteration. For a 30^3 voxel mesh, $\mathbf{K}$ has over 80,000 unknowns.
- **L-BFGS** avoids forming $\mathbf{K}$ explicitly but takes hundreds of iterations per load step.
- **AMG** allows solving the linear system in near-linear time by using a hierarchy of coarse-grained meshes to eliminate low-frequency error modes.

This makes the **Newton-AMG** solver the primary tool for generating large-scale datasets required for high-fidelity neural surrogate training.

