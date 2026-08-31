# Data Processing and Integrity

High-fidelity neural surrogates require clean, physically consistent training datasets. The `DataProcessor` module (`src/hytom/microscale/processing.py`) implements a multi-stage pipeline to filter numerical artifacts and outliers from raw homogenization results.


---

## 1. Automated Processing Pipeline

The initial `process_data()` stage applies several baseline operations to ensure every sample is ready for training:

1.  **Metric Standardization**: Converts all energy and stress tensors from base SI units to Megapascals (MPa) for numerical stability.
2.  **Strain Computation**: Transforms applied deformation gradients $\mathbf{F}$ into the objective **Green-Lagrange Strain Tensor** ($\mathbf{E}$).
3.  **Deduplication**: Identifies and removes "plateau" points where the microscale solver advanced minimally, preventing the neural network from overfitting to stationary states.
4.  **Zero-Strain Anchoring**: Explicitly injects the undeformed state ($\mathbf{E}=0, \Psi=0, \mathbf{S}=0$) into every load path to ensure the surrogate accurately captures the reference configuration.

---

## 2. Statistical Outlier Rejection

Nonlinear FEA simulations occasionally encounter convergence failures or localized instability. HyTOM utilizes robust statistical methods to prune these anomalies.

### 2.1 Global IQR Rejection
We utilize the **Interquartile Range (IQR)** to identify unphysical energy spikes. Data points exceeding the threshold defined by $Q_3 + 1.5 \cdot \text{IQR}$ are discarded.

### 2.2 Per-Mode Filtering
Because different loading conditions (e.g., volumetric compression vs. simple shear) generate vastly different stress magnitudes, HyTOM applies IQR thresholds independently to each unique deformation mode. This ensures that high-stress but physically valid modes are preserved while outliers in low-stress modes are successfully removed.

---

## 3. Physical Jacobian Validation

To prevent the inclusion of self-intersecting or collapsed microstructures, every sample is subjected to a strict **Jacobian Gate**:

-   **Volume Check**: $J = \det(\mathbf{F})$ must remain within the trusted domain of hyperelasticity (typically $J \in [0.7, 2.0]$).
-   **Stability Guard**: Samples with $J \le 0$ (element inversion) are discarded immediately, as they represent unphysical configurations that would destabilize global structural optimization.

---

## 4. Diagnostics and Visualization

The `DataProcessor` provides integrated plotting tools to audit dataset health before training:

-   **`plot_invariant_coverage`**: Visualizes the density of the sampled strain space using $I_1$ and $J$ hexbin plots.
-   **`plot_energy_landscape`**: Maps the energy potential over the macroscopic invariant space to detect gaps in sampling.
-   **`plot_target_distributions`**: Generates histograms of stress and energy components to verify a smooth distribution of training targets.
