# API Reference

This section provides technical documentation for the `hytom` package, automatically generated from the source code.

## 🏗 Package Architecture

HyTOM is divided into five main functional blocks:
- **Macroscale**: Global structural topology optimization, FEA, and adjoint solvers.
- **Material**: Hyperelastic constitutive laws and strain energy formulations.
- **Microscale**: Voxel-based homogenization, periodic boundary conditions, and property extraction.
- **Neural**: Physics-informed neural surrogates (PINNs) and training pipelines.
- **Geometry**: Lattice generation, graph representations, and 3D mesh processing.
- **Utilities**: JAX helpers, logging, I/O, and plotting utilities.

---

## 1. Macroscale Optimization

### Applications & Configuration
::: hytom.macroscale.base_app
::: hytom.macroscale.solid_app
::: hytom.macroscale.neural_app
::: hytom.macroscale.config

### Solvers
::: hytom.macroscale.solid_solver
::: hytom.macroscale.neural_solver

### Core Components
::: hytom.macroscale.fea
::: hytom.macroscale.mapping
::: hytom.macroscale.filtering
::: hytom.macroscale.optimization

---

## 2. Material Models & Constitutive Laws

### Constitutive Models & Registry
::: hytom.material.constitutive
::: hytom.material.presets

### Hyperelastic Formulations
::: hytom.material.hyperelastic.abaqus_standard
::: hytom.material.hyperelastic.log_strain

---

## 3. Microscale Homogenization

::: hytom.microscale.homogenization
::: hytom.microscale.processing
::: hytom.microscale.micro_utils

---

## 4. Neural Surrogate Models

::: hytom.neural.surrogate
::: hytom.neural.models
::: hytom.neural.dataset
::: hytom.neural.training_utils

---

## 5. Geometry & Lattices

::: hytom.geometry.lattice
::: hytom.geometry.graph
::: hytom.geometry.mesh
::: hytom.geometry.tiling

---

## 6. Utilities

::: hytom.utils.jax_utils
::: hytom.utils.logging
::: hytom.utils.io
::: hytom.utils.plotting
::: hytom.utils.registry

