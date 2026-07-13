# HyTOM Tutorials

Welcome to the HyTOM tutorials! These guides are designed to walk you through the entire multiscale design lifecycle, from raw lattice generation to final optimized structures.

## Roadmap to Multiscale Design

To successfully design a metamaterial structure using HyTOM, follow these three stages in order:

### 1. [Generating Homogenization Data](01_homogenization.md)
Learn how to define a 3D unit cell (e.g., BCC, Octet), voxelize it, and run thousands of microscopic FEA simulations to "map" its energy landscape.

### 2. [Training the Neural Surrogate](02_training.md)
Once you have your dataset, learn how to train a **Physics-Informed Neural Network (PINN)**. This model will "memorize" the results from Step 1, providing near-instant property evaluations for the global optimizer.

### 3. [Running Topology Optimization](03_optimization.md)
Finally, use your trained surrogate to optimize a global structure (e.g., a cantilever beam or bridge). This tutorial covers setting up loads, boundary conditions, and running the multiscale design loop.

---

## 🛠 Prerequisites
Before starting, ensure you have followed the [Quick Start Guide](../00_quick_start.md) and have a working installation of HyTOM with JAX/Flax.
