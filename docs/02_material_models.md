# 2. Material Models and Constitutive Laws

HyTOM is built on the foundations of nonlinear continuum mechanics. This page details the hyperelastic constitutive models and the flexible formulation registry used across the framework.

---

## 1. Kinematics of Finite Strains

Unlike linear elasticity, HyTOM is designed for the **Finite Strain** regime, where displacements and rotations are significant.

### 1.1 Deformation Gradient ($\mathbf{F}$)
The deformation gradient tensor $\mathbf{F}$ maps a material vector in the reference configuration $d\mathbf{X}$ to the deformed configuration $d\mathbf{x}$:
$$ \mathbf{F} = \frac{\partial \mathbf{x}}{\partial \mathbf{X}} = \mathbf{I} + \nabla \mathbf{u} $$
Where $\mathbf{u}$ is the displacement field and $\mathbf{I}$ is the identity tensor.

### 1.2 Objective Strain Measures
To ensure frame-indifference, HyTOM utilizes the **Green-Lagrange Strain Tensor** ($\mathbf{E}$):
$$ \mathbf{E} = \frac{1}{2}(\mathbf{C} - \mathbf{I}) = \frac{1}{2}(\mathbf{F}^T \mathbf{F} - \mathbf{I}) $$
The volumetric change is quantified by the Jacobian $J = \det(\mathbf{F})$.

---

## 2. Material Registry: `ConstitutiveLaws`

HyTOM features a centralized registry in `src/hytom/material/constitutive.py`, supporting standard and specialized hyperelastic models.

### 2.1 Supported Models
-   **Neo-Hookean**: The simplest nonlinear model, ideal for moderate strains.
-   **Ogden**: A robust, multi-term power-law model calibrated for high-stretch elastomers (e.g., TPU70A).
-   **Yeoh**: A third-order polynomial model suitable for materials with significant stiffening at large strains.

### 2.2 Volumetric Formulations
A critical feature of HyTOM is the ability to swap between volumetric energy formulations depending on the material's compressibility:

-   **`abaqus_standard`**: A decoupled formulation split into isochoric and volumetric parts. Recommended for nearly-incompressible materials ($\nu \to 0.5$).
-   **`log_strain` (Simo-Pister)**: A coupled formulation utilizing logarithmic volumetric terms. This is the **default for metamaterials**, as it provides superior stability and physical fidelity for compressible lattice structures.

$$ \Psi_{SP} = \frac{\mu}{2}(I_1 - 3 - 2\ln J) + \frac{\lambda}{2}(\ln J)^2 $$

---

## 3. Automatic Stress Derivation

In HyTOM, stresses are never calculated using manual analytical derivatives. Instead, we leverage **JAX Automatic Differentiation** to ensure exact consistency between the energy potential $\Psi$ and the resulting stress tensors.

### 3.1 2nd Piola-Kirchhoff Stress ($\mathbf{S}$)
The 2nd PK stress is derived as the gradient of the energy density with respect to the Green-Lagrange strain:
$$ \mathbf{S} = \frac{\partial \Psi}{\partial \mathbf{E}} = \text{jax.grad}(\Psi)(\mathbf{E}) $$

### 3.2 Physical Cauchy Stress ($\boldsymbol{\sigma}$)
The true stress in the deformed configuration is computed by pushing forward the 2nd PK stress:
$$ \boldsymbol{\sigma} = \frac{1}{J} \mathbf{F} \mathbf{S} \mathbf{F}^T $$

---

## 4. Multiscale Homogenization Logic

To characterize a lattice architecture, HyTOM solves a microscale equilibrium problem on an **RVE** subject to **Periodic Boundary Conditions (PBCs)**.

### 4.1 Hill-Mandel Condition
The homogenized macroscopic energy $\langle \Psi \rangle$ is defined as the volume average of the microscopic energy field:
$$ \Psi_{macro} = \frac{1}{V_{RVE}} \int_{\Omega_{RVE}} \Psi_{micro}(\mathbf{F}(\mathbf{X})) \, dV $$

By sampling this relationship across a wide range of deformation modes ($F_{macro}$), we generate the high-fidelity datasets required to train the **Neural Surrogates**.
