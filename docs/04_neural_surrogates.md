# 4. Neural Surrogate Models

The neural surrogate module (`src/hytom/neural/`) is the high-performance bridge between scales. It replaces expensive microscale FEA with a fast, differentiable neural network that predicts the material's mechanical response with millisecond latency.

---

## 1. Network Architecture: `HyperElasticMLP`

HyTOM utilizes a specialized Multi-Layer Perceptron (MLP) architecture implemented in **Flax**.

-   **Inputs**: The network consumes the flattened Green-Lagrange strain tensor $\mathbf{E}$ (9 components) and the macroscopic volume fraction $v_f$ (1 component).
-   **Softplus Activation**: We use the **Softplus** activation function throughout. This ensures that the energy potential $\Psi$ is $C^2$ continuous, which is a mathematical requirement for deriving smooth stress and stiffness tensors.
-   **Output**: A single scalar value representing the normalized Strain Energy Density $\Psi$.

```python
from hytom.neural.models import HyperElasticMLP

# Standard configuration: 3 hidden layers, 64 neurons each
model = HyperElasticMLP(hidden_dims=[64, 64, 64])
```

---

## 2. Physics-Informed Training (PINN)

Unlike a generic regressor, the HyTOM surrogate is **Physics-Informed**. The stress is not treated as an independent output; instead, it is derived from the predicted energy via **JAX Automatic Differentiation**.

### 2.1 Composite Loss Function

The training objective minimizes a weighted sum of the energy and stress errors:

$$ \mathcal{L}_{total} = w_{\Psi} \cdot \text{MSE}(\Psi_{pred}, \Psi_{true}) + w_{S} \cdot \text{MSE}(\mathbf{S}_{pred}, \mathbf{S}_{true}) $$

Where $\mathbf{S}_{pred}$ is computed analytically:
$$ \mathbf{S}_{pred} = \frac{\partial \text{NN}(\mathbf{E}, v_f)}{\partial \mathbf{E}} $$

This formulation ensures the neural network learns the physical *gradient* of the material response, which is essential for stable convergence in the macroscale solver.

---

## 3. High-Performance Training Pipeline

The `SurrogateModel` class encapsulates the JAX-accelerated training logic, supporting:

-   **Task Parallel Mode**: Automatically detects multiple GPUs and utilizes `jax.pmap` for data-parallel training.
-   **XLA Compilation**: The entire epoch (shuffling, training, and validation) is compiled into a single XLA kernel for maximum throughput.
-   **Exponential LR Decay**: Integrated learning rate scheduling to refine convergence in the final stages of training.

```python
from hytom.neural.surrogate import SurrogateModel

surrogate = SurrogateModel(hidden_dims=[128, 128, 128])
surrogate.train(dataset, output_dir="models/lattice_pinn", epochs=5000, batch_size=256)
```

---

## 4. Stability & Verification

### 4.1 Zero-Strain "Ghost" Corrections
To prevent numerical drift, the surrogate includes logic to compute and subtract the "ghost" energy and stress at zero strain ($\mathbf{E}=0$). This ensures that the structure is in a perfectly stress-free state at its undeformed configuration.

### 4.2 Automated Inspection (`inspect`)
The `inspect()` method runs a suite of sanity checks:
1.  **Zero-State Check**: Verifies that $\Psi \approx 0$ and $\text{trace}(\mathbf{S}) \approx 0$ at zero strain.
2.  **Derivative Validity**: Compares analytical JAX gradients against numerical finite-differences to ensure the network surface is smooth and accurate.

---

## 5. Deployment in the Macroscale Solver

Once trained, the surrogate is loaded by the `NeuralHyperelasticSolver`. It evaluates the energy potential at every Gauss point across the entire macroscopic mesh in a single vectorized JAX call, providing a massive speedup over traditional homogenization-on-the-fly.
