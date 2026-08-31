# Tutorial 02: Training the Neural Surrogate

In this tutorial, we will train a **Physics-Informed Neural Network (PINN)** to serve as a fast surrogate for our lattice material. This model replaces expensive micro-FEA with immediate property evaluations.

## 1. Preparing the Training Script
HyTOM uses a Multi-Layer Perceptron (MLP) implemented in **Flax**. The network learns to predict the Strain Energy Density ($\Psi$) while its gradients automatically match the stress ($\mathbf{S} = \partial \Psi / \partial \mathbf{E}$).

### Python API Setup
```python
from hytom.neural.dataset import HomogenizationDataset
from hytom.neural.surrogate import SurrogateModel

# Load processed training dataset
dataset = HomogenizationDataset("TPU70A/bcc_25/neural_surrogate_model/training_data.npz")

# Initialize PINN Surrogate with desired hidden layers
surrogate = SurrogateModel(
    hidden_dims=[128, 128, 128, 128, 128],
    learning_rate=2e-3
)
```

## 2. Launching the Training Loop
Ensure your `training_data.npz` (from Tutorial 01) is in place.

### CLI Execution
Run the automated training script:
```bash
python workflows/train_pinn_surrogates.py --lattice bcc_25 --epochs 2500
```
Or use the interactive notebook [`workflows/02_Surrogate_Training.ipynb`](https://github.com/hithesh139/HyTOM/blob/main/workflows/02_Surrogate_Training.ipynb).

The script will:
1.  **Load Data**: Tensors are moved to the GPU/TPU (via `jax.device_put`).
2.  **Optimize**: Uses the **Adam** optimizer from the `optax` library with exponential learning rate decay.
3.  **Monitor Loss**: Tracks composite Energy Loss and 2nd PK Stress Loss:
    $$ \mathcal{L} = w_{\Psi} \cdot \text{MSE}(\Psi_{pred}, \Psi_{true}) + w_S \cdot \text{MSE}(\mathbf{S}_{pred}, \mathbf{S}_{true}) $$
4.  **Save Model**: Weights, architecture metadata, and normalization statistics are saved to `TPU70A/bcc_25/neural_surrogate_model/`.

## 3. Inspecting and Verifying the Surrogate
After training, it is critical to verify the physics. A poorly trained surrogate will cause the global optimizer to diverge.

### Automatic Verification
The `SurrogateModel.inspect()` method can be called to verify model health:
```python
surrogate.inspect()
```
It checks:
- **Zero-Strain condition**: Does the energy $\to 0$ and stress $\to 0$ when the strain is 0?
- **Smoothness**: Are there numerical "kinks" or non-convex regions in the energy landscape?
- **Gradient Consistency**: Do analytical JAX gradients match finite-difference gradients?

---

## 🚀 Next Steps
With your surrogate ready, proceed to [Tutorial 03: Running Topology Optimization](03_optimization.md).

