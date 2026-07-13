# Tutorial 02: Training the Neural Surrogate

In this tutorial, we will train a **Physics-Informed Neural Network (PINN)** to serve as a fast surrogate for our lattice material. This model replaces expensive micro-FEA with immediate property evaluations.

## 1. Preparing the Training Script
HyTOM uses a Multi-Layer Perceptron (MLP) implemented in **Flax**. The network learns to predict the Strain Energy Density ($\Psi$) while its gradients automatically match the stress.

### Configuration
Open `workflows/train_neural_model.py` and adjust the hyperparameters if necessary:
```python
hidden_dims = [64, 64, 64]  # Typical architecture
learning_rate = 1e-3
epochs = 2000
```

## 2. Launching the Training Loop
Ensure your `training_data.npz` (from Tutorial 01) is in place.

### Execution
Run the training script:
```bash
python workflows/train_neural_model.py --lattice bcc --res 25 --epochs 1000
```

The script will:
1.  **Load Data**: Tensors are moved to the GPU/TPU (via `jax.device_put`).
2.  **Optimize**: Uses the **Adam** optimizer from the `optax` library.
3.  **Monitor Loss**: Tracks both Energy Error and Stress Error.
4.  **Save Model**: Weights and normalization statistics are saved to `results/neural_surrogate_model/bcc_25/`.

## 3. Inspecting and Verifying the Surrogate
After training, it is critical to verify the physics. A poorly trained surrogate will cause the global optimizer to diverge.

### Automatic Verification
The `SurrogateModel.inspect()` method is automatically called at the end of training. It checks:
- **Zero-Strain condition**: Does the energy $\to 0$ when the strain is 0?
- **Smoothness**: Are there numerical "kinks" in the energy landscape?
- **Gradient Consistency**: Do analytical JAX gradients match finite-difference gradients?

If high errors are reported, consider increasing the number of training samples or adjusting the network width.

---

## 🚀 Next Steps
With your surrogate ready, proceed to [Tutorial 03: Running Topology Optimization](03_optimization.md).
