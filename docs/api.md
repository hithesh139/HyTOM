# API Reference

This section provides technical documentation for the `hytom` package, automatically generated from the source code. 

## 🏗 Package Architecture

HyTOM is divided into four main functional blocks:
- **Macroscale**: Global structural optimization and FEA.
- **Microscale**: Voxel-based homogenization and property extraction.
- **Neural**: Physics-informed neural surrogates (PINNs).
- **Geometry**: Lattice generation and 3D mesh processing.

---

## 1. Macroscale Optimization
### Applications
::: hytom.macroscale.solid_app
::: hytom.macroscale.neural_app

### Solvers
::: hytom.macroscale.solid_solver
::: hytom.macroscale.neural_solver

### Core Components
::: hytom.macroscale.fea
::: hytom.macroscale.mapping
::: hytom.macroscale.filtering
::: hytom.macroscale.optimization

## 2. Microscale Homogenization
::: hytom.microscale.homogenization
::: hytom.microscale.processing
::: hytom.microscale.micro_utils

## 3. Neural Surrogate Models
::: hytom.neural.surrogate
::: hytom.neural.models
::: hytom.neural.dataset

## 4. Geometry & Lattices
::: hytom.geometry.lattice
::: hytom.geometry.graph
::: hytom.geometry.mesh
::: hytom.geometry.tiling

## 5. Utilities
::: hytom.utils.jax_utils
::: hytom.utils.logging
::: hytom.utils.io
::: hytom.utils.plotting
::: hytom.utils.registry
