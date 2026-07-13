
import os
import json
import pickle
import jax
import jax.numpy as jnp
import optax
from typing import Sequence, Any, Optional, Tuple
from .models import HyperElasticMLP
from .dataset import HomogenizationDataset

# JAX initialization is handled centrally in HyTOM/__init__.py

class SurrogateModel:
    """
    High-level interface for the PINN surrogate model.
    Encapsulates state, training loop, physics-based prediction, and I/O.
    """
    def __init__(self, hidden_dims: Sequence[int] = [64, 64, 64], learning_rate: float = 1e-3, 
                 seed: int = 42, device: Optional[Any] = None):
        self.model = HyperElasticMLP(hidden_dims=hidden_dims)
        self.learning_rate = learning_rate
        self.key = jax.random.PRNGKey(seed)
        self.params = None
        self.norm_stats = None
        self.hidden_dims = hidden_dims
        self.history = None
        self.dataset = None # Handle for bundled dataset
        
        # JAX Device Detection
        if device is not None:
            self.devices = [device]
            self.num_devices = 1
            print(f"JAX pinning model to specific device: {device}. Using JIT.")
        else:
            self.devices = jax.local_devices()
            self.num_devices = len(self.devices)
            if self.num_devices > 1:
                print(f"JAX detected {self.num_devices} devices. Using PMAP for data-parallel training.")
            else:
                print(f"JAX detected {self.num_devices} device. Using JIT for single-device training.")
        
        # JIT/PMAP logic
        self._train_step_compiled = None
        self._predict_batch = jax.jit(self.predict_logic, static_argnums=(3,))

    # --- Core JAX Logic (Static Methods) ---

    @staticmethod
    def predict_logic(params, E_tensor, vf, apply_fn):
        """
        Jitted prediction function.
        Computes Energy (Psi) and Stress (S) via Automatic Differentiation.
        """
        def energy_fn(E_single, v_single):
            # Flatten E for the dense network
            E_flat = E_single.reshape(-1)
            # Forward pass
            psi = apply_fn({'params': params}, E_flat, v_single)
            return psi[0] # Return scalar

        # Vectorize Gradient Calculation (vmap)
        # jax.grad(energy_fn, argnums=0) computes dPsi/dE
        batch_grad_fn = jax.vmap(jax.value_and_grad(energy_fn), in_axes=(0, 0))
        psi_pred, S_pred = batch_grad_fn(E_tensor, vf)
        
        return psi_pred.reshape(-1, 1), S_pred

    @staticmethod
    def loss_fn(params, E, vf, Psi_true, S_true, apply_fn, weights):
        """
        Composite Loss Function = w_psi * MSE(Psi) + w_s * MSE(Stress)
        """
        psi_pred, S_pred = SurrogateModel.predict_logic(params, E, vf, apply_fn)
        
        loss_psi = jnp.mean((psi_pred - Psi_true)**2)
        loss_S = jnp.mean((S_pred - S_true)**2)
        
        total_loss = weights[0] * loss_psi + weights[1] * loss_S
        return total_loss, (loss_psi, loss_S)

    @staticmethod
    def train_step_logic(params, opt_state, batch, apply_fn, weights, update_fn, pmapped=False):
        """Single optimization step."""
        E, vf = batch['E'], batch['vf']
        Psi, S = batch['Psi'], batch['S']
        
        (loss, (l_psi, l_s)), grads = jax.value_and_grad(SurrogateModel.loss_fn, has_aux=True)(
            params, E, vf, Psi, S, apply_fn, weights
        )
        
        if pmapped:
            # Average gradients across devices
            grads = jax.lax.pmean(grads, axis_name='batch')
            loss = jax.lax.pmean(loss, axis_name='batch')
            l_psi = jax.lax.pmean(l_psi, axis_name='batch')
            l_s = jax.lax.pmean(l_s, axis_name='batch')

        updates, opt_state = update_fn(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, l_psi, l_s

    @staticmethod
    def epoch_step_logic(params, opt_state, batches, apply_fn, weights, update_fn, pmapped=False):
        """Full epoch step using lax.scan."""
        def scan_fn(carry, batch):
            p, s = carry
            p, s, loss, l_psi, l_s = SurrogateModel.train_step_logic(
                p, s, batch, apply_fn, weights, update_fn, pmapped=pmapped
            )
            return (p, s), (loss, l_psi, l_s)
        
        (params, opt_state), (losses, l_psis, l_ss) = jax.lax.scan(
            scan_fn, (params, opt_state), batches
        )
        
        # Return averaged metrics over the epoch
        return params, opt_state, jnp.mean(losses), jnp.mean(l_psis), jnp.mean(l_ss)

    # --- Public API ---

    def train(self, dataset: HomogenizationDataset, output_dir: Optional[str] = None, 
              epochs: int = 1000, batch_size: int = 128, trial: Optional[Any] = None,
              weights: Optional[Sequence[float]] = None, checkpoint_freq: int = 100,
              resume: bool = True, force_fresh_stats: bool = False,
              callback: Optional[Any] = None) -> float:
        """
        Trains the model on the provided dataset and returns the best validation loss.
        """
        self.dataset = dataset # Keep reference for saving
        print(f"{'='*40}\nTraining PINN Surrogate (Task Parallel Mode)\n{'='*40}")
        train_data, test_data = dataset.get_train_test_split()
        self.norm_stats = dataset.stats
        
        # Determine scheduler settings
        steps_per_epoch = max(1, train_data['E'].shape[0] // batch_size)
        
        # We use a gradual exponential decay for long runs to improve stability
        # Reduces LR by ~10x over 5000 epochs if decay_rate=0.9995
        if epochs > 500:
            lr_schedule = optax.exponential_decay(
                init_value=self.learning_rate,
                transition_steps=steps_per_epoch,
                decay_rate=0.9995 if epochs >= 1000 else 0.999,
                staircase=False
            )
            optimizer = optax.adam(lr_schedule)
            print(f"Using Exponential LR Decay (Initial: {self.learning_rate:.2e})")
        else:
            optimizer = optax.adam(self.learning_rate)
            print(f"Using Constant Learning Rate: {self.learning_rate:.2e}")

        update_fn = optimizer.update
        apply_fn = self.model.apply

        # --- Resumption Logic ---
        start_epoch = 0
        if resume and output_dir:
            # 1. Try to find latest checkpoint if params are not already loaded
            if self.params is None:
                latest_suffix = self._find_latest_checkpoint(output_dir)
                if latest_suffix:
                    print(f"Auto-resuming from checkpoint: {latest_suffix}")
                    self.load(os.path.join(output_dir, "checkpoints"), suffix=latest_suffix, ignore_stats=force_fresh_stats)
                elif os.path.exists(os.path.join(output_dir, "surrogate_params.pkl")):
                    print(f"Resuming from final model in {output_dir}")
                    self.load(output_dir, ignore_stats=force_fresh_stats)

            # 2. Determine start epoch from history
            if self.history and 'train_loss' in self.history:
                start_epoch = len(self.history['train_loss'])
                if start_epoch >= epochs:
                    print(f"Model already trained for {start_epoch} epochs. Skipping training.")
                    return self.history['val_loss'][-1] if self.history['val_loss'] else 0.0
                print(f"Resuming training from epoch {start_epoch+1}")

        # Initialize Parameters only if not loaded
        if self.params is None:
            # Initialize Parameters (Single sample rank-1 to avoid rank-mismatches in vmap)
            dummy_E = jnp.zeros((9,))
            dummy_vf = jnp.zeros((1,))
            variables = self.model.init(self.key, dummy_E, dummy_vf)
            self.params = variables['params']
            print("Initialized model parameters from scratch.")
        
        # Optimizer Setup (Resume state if loaded, else init)
        # Note: We must re-init optimizer to get the correct state structure, 
        # then we overwrite with loaded state if it exists.
        initial_opt_state = optimizer.init(self.params)
        if hasattr(self, '_loaded_opt_state') and self._loaded_opt_state is not None:
            opt_state = self._loaded_opt_state
            self._loaded_opt_state = None # Clear after use
            print("Restored optimizer state.")
        else:
            opt_state = initial_opt_state
        
        # Physics Weighting: w_psi * L_psi + w_s * L_s
        # Default to equal weighting [1.0, 1.0] if not provided
        train_weights = jnp.array(weights if weights is not None else [1.0, 1.0])
        
        N = train_data['E'].shape[0]
        steps_per_epoch = max(1, N // batch_size)
        best_loss = float('inf')
        
        if self.history is None:
            self.history = {
                'train_loss': [],
                'val_loss': [],
                'loss_psi': [],
                'loss_s': [],
                'val_loss_psi': [],
                'val_loss_s': []
            }
        
        # 1. Compile Training Step (JIT or PMAP)
        if self.num_devices > 1:
            self._epoch_step_compiled = jax.pmap(
                lambda p, s, b, w: self.epoch_step_logic(p, s, b, apply_fn, w, update_fn, pmapped=True),
                axis_name='batch',
                donate_argnums=(0, 1)
            )
            # Replicate Params and Opt State
            self.params = jax.device_put_replicated(self.params, self.devices)
            opt_state = jax.device_put_replicated(opt_state, self.devices)
            train_weights_dist = jax.device_put_replicated(train_weights, self.devices)
        else:
            self._epoch_step_compiled = jax.jit(
                lambda p, s, b, w: self.epoch_step_logic(p, s, b, apply_fn, w, update_fn, pmapped=False)
            )
            train_weights_dist = train_weights

        # 2. Pre-transfer entire dataset to device memory
        train_device_data = {
            'E': jax.device_put(jnp.array(train_data['E'])),
            'vf': jax.device_put(jnp.array(train_data['vf'])),
            'Psi': jax.device_put(jnp.array(train_data['Psi'])),
            'S': jax.device_put(jnp.array(train_data['S']))
        }
        
        for epoch in range(start_epoch, epochs):
            self.key, subkey = jax.random.split(self.key)
            perm = jax.random.permutation(subkey, jnp.arange(N))
            
            # Helper to reshape/shuffled data for the epoch Scan
            def prepare_batches(data):
                # We prioritize speed: Shuffling is done in Python-land once per epoch, 
                # but the inner loop is entirely compiled.
                shuffled = data[perm[:steps_per_epoch * batch_size]]
                if self.num_devices > 1:
                    # Target shape for Scan inside PMAP: (num_devices, steps, batch_size_per_device, ...)
                    b = shuffled.reshape(steps_per_epoch, self.num_devices, -1, *shuffled.shape[1:])
                    return jnp.swapaxes(b, 0, 1)
                return shuffled.reshape(steps_per_epoch, -1, *shuffled.shape[1:])

            batches = {
                'E': prepare_batches(train_device_data['E']),
                'vf': prepare_batches(train_device_data['vf']),
                'Psi': prepare_batches(train_device_data['Psi']),
                'S': prepare_batches(train_device_data['S'])
            }
            
            self.params, opt_state, loss, l_psi, l_s = self._epoch_step_compiled(
                self.params, opt_state, batches, train_weights_dist
            )
            
            # Reduce back to single device for validation and history
            if self.num_devices > 1:
                cur_params = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], self.params))
                cur_loss = jax.device_get(loss[0])
                cur_l_psi = jax.device_get(l_psi[0])
                cur_l_s = jax.device_get(l_s[0])
            else:
                cur_params = self.params
                cur_loss, cur_l_psi, cur_l_s = loss, l_psi, l_s

            # Validation
            val_psi, val_s = self._predict_batch(cur_params, test_data['E'], test_data['vf'], apply_fn)
            
            # Components
            v_l_psi = jnp.mean((val_psi - test_data['Psi'])**2)
            v_l_s = jnp.mean((val_s - test_data['S'])**2)
            
            # Overall Val Loss (Weighted to match training objective)
            val_loss = train_weights[0] * v_l_psi + train_weights[1] * v_l_s
            val_loss_scalar = float(val_loss)

            # Record History
            self.history['train_loss'].append(float(cur_loss))
            self.history['val_loss'].append(val_loss_scalar)
            self.history['loss_psi'].append(float(cur_l_psi))
            self.history['loss_s'].append(float(cur_l_s))
            self.history['val_loss_psi'].append(float(v_l_psi))
            self.history['val_loss_s'].append(float(v_l_s))

            # Logging
            if (epoch+1) % 50 == 0 or epoch == 0:
                lr_val = self.learning_rate # Default
                if epochs > 500:
                    # Extract current LR from schedule if possible
                    lr_val = self.learning_rate * (0.9995 if epochs >= 1000 else 0.999) ** (epoch * steps_per_epoch / steps_per_epoch)
                
                print(f"Epoch {epoch+1:4d} | Val Loss: {val_loss_scalar:.6e} [Psi: {float(v_l_psi):.4e}, S: {float(v_l_s):.4e}] | Train Loss: {float(cur_loss):.6e} | LR: {lr_val:.2e}")
            
            # --- Divergence Guard ---
            # If loss spikes to catastrophic levels (usually > 0.5 for normalized PINNs)
            if epoch > 100 and val_loss_scalar > 0.5 and val_loss_scalar > 5 * best_loss:
                print(f"\n[HyTOM] WARNING: Catastrophic divergence detected at epoch {epoch+1} (Loss: {val_loss_scalar:.4e}).")
                print("[HyTOM] Stopping training to prevent resource waste. Consider reducing learning rate or checking data.")
                break
            
            # Checkpointing
            if output_dir and (epoch+1) % checkpoint_freq == 0:
                ckpt_dir = os.path.join(output_dir, "checkpoints")
                # Temporarily store opt_state for saving
                self.opt_state_to_save = opt_state
                self.save(ckpt_dir, suffix=f"_epoch_{epoch+1}")
                self.opt_state_to_save = None
                
                if callback is not None:
                    try: callback(self.history, epoch + 1)
                    except Exception as e: print(f"  [Surrogate] Callback error: {e}")
                
            best_loss = min(best_loss, val_loss_scalar)
            
            # Optuna Pruning Hook
            if trial is not None:
                import optuna
                trial.report(val_loss_scalar, epoch)
                trial.set_user_attr("val_loss_psi", float(v_l_psi))
                trial.set_user_attr("val_loss_s", float(v_l_s))
                if trial.should_prune():
                    raise optuna.TrialPruned()

        if output_dir:
            self.opt_state_to_save = opt_state
            self.save(output_dir, dataset=self.dataset)
            self.opt_state_to_save = None
            
        return best_loss

    def _find_latest_checkpoint(self, output_dir: str) -> Optional[str]:
        """Scans the output directory for the latest checkpoint folder/file."""
        import glob
        import re
        
        ckpt_path = os.path.join(output_dir, "checkpoints")
        if not os.path.exists(ckpt_path):
            return None
            
        # Look for surrogate_params_epoch_X.pkl
        files = glob.glob(os.path.join(ckpt_path, "surrogate_params_epoch_*.pkl"))
        if not files:
            return None
            
        # Extract epoch numbers and find the max
        epochs = []
        for f in files:
            match = re.search(r'epoch_(\d+)', f)
            if match:
                epochs.append(int(match.group(1)))
        
        if not epochs:
            return None
            
        latest_epoch = max(epochs)
        return f"_epoch_{latest_epoch}"

    def predict(self, E: jax.Array, vf: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """
        Public prediction interface.
        
        Args:
            E: Strain tensor(s) of shape (Batch, 3, 3).
            vf: Volume fraction(s) of shape (Batch, 1).
            
        Returns:
            Psi: Strain energy density (Batch, 1).
            S: 2nd Piola-Kirchhoff stress (Batch, 3, 3).
        """
        if self.params is None:
            raise ValueError("Model parameters not loaded or initialized.")
        
        # Handle replicated parameters if loaded from a pmapped training session
        p = self.params
        if self.num_devices > 1 and jax.tree_util.tree_leaves(p)[0].ndim > jax.tree_util.tree_leaves(p)[0].ndim - 1: # Basic check for replication
             # This is a bit naive, better to just ensure predict always gets single-device params
             pass 

        return self._predict_batch(self.params, E, vf, self.model.apply)

    def save(self, output_dir: str, suffix: str = "", dataset: Optional[HomogenizationDataset] = None):
        """Saves parameters and config to disk."""
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"surrogate_params{suffix}.pkl"), 'wb') as f:
            pickle.dump(self.params, f)
        with open(os.path.join(output_dir, f"norm_stats{suffix}.pkl"), 'wb') as f:
            pickle.dump(self.norm_stats, f)
        with open(os.path.join(output_dir, f"config{suffix}.json"), 'w') as f:
            json.dump({'hidden_dims': self.hidden_dims}, f)
        
        if hasattr(self, 'opt_state_to_save') and self.opt_state_to_save is not None:
            with open(os.path.join(output_dir, f"optimizer_state{suffix}.pkl"), 'wb') as f:
                pickle.dump(self.opt_state_to_save, f)
        
        # Save History
        if self.history is not None:
            with open(os.path.join(output_dir, f"history{suffix}.json"), 'w') as f:
                json.dump(self.history, f, indent=4)
        
        # Bundle Dataset
        if dataset is not None and hasattr(dataset, 'data_path'):
            import shutil
            target_data_path = os.path.join(output_dir, f"dataset{suffix}.npz")
            if os.path.exists(dataset.data_path) and not os.path.exists(target_data_path):
                shutil.copy(dataset.data_path, target_data_path)
                print(f"Dataset archived to {target_data_path}")
                
        print(f"Model saved to {output_dir}")

    def load(self, model_dir: str, suffix: str = "", ignore_stats: bool = False):
        """Loads parameters and config from disk."""
        try:
            params_path = os.path.join(model_dir, f"surrogate_params{suffix}.pkl")
            with open(params_path, 'rb') as f:
                self.params = pickle.load(f)
            
            if not ignore_stats:
                stats_path = os.path.join(model_dir, f"norm_stats{suffix}.pkl")
                with open(stats_path, 'rb') as f:
                    self.norm_stats = pickle.load(f)
            else:
                print("  [Surrogate] Preserving current normalization statistics (ignoring disk stats).")
            
            config_path = os.path.join(model_dir, f"config{suffix}.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    cfg = json.load(f)
                    self.hidden_dims = cfg.get('hidden_dims', [64, 64, 64])
                    self.model = HyperElasticMLP(hidden_dims=self.hidden_dims)
            
            history_path = os.path.join(model_dir, f"history{suffix}.json")
            if os.path.exists(history_path):
                with open(history_path, 'r') as f:
                    self.history = json.load(f)
            
            opt_path = os.path.join(model_dir, f"optimizer_state{suffix}.pkl")
            if os.path.exists(opt_path):
                with open(opt_path, 'rb') as f:
                    self._loaded_opt_state = pickle.load(f)
            
            # Load Bundled Dataset if present
            dataset_path = os.path.join(model_dir, f"dataset{suffix}.npz")
            if os.path.exists(dataset_path):
                self.dataset = HomogenizationDataset(dataset_path)
                print(f"Bundled dataset restored from {dataset_path}")
                    
            print(f"Model loaded from {model_dir} (suffix: {suffix})")
        except FileNotFoundError:
            print(f"Error: Could not load model from {model_dir}")

    def inspect(self):
        """
        Runs sanity checks on the model (Zero Strain State, Derivative Validity).
        """
        if self.params is None:
            print("Model not loaded.")
            return

        print("\n--- Model Inspection (Derivative Check) ---")
        
        # 1. Zero Strain Check
        # Physically, at zero strain, Energy should be min (mapped to 0) and Stress should be 0.
        E_0 = jnp.zeros((1, 3, 3))
        vf_0 = jnp.array([[0.5]]) # Mid-range volume
        
        psi_0, S_0 = self._predict_batch(self.params, E_0, vf_0, self.model.apply)
        print(f"State Zero (E=0):")
        print(f"  Psi (Pred):   {psi_0[0,0]:.6f}")
        print(f"  Stress Trace: {jnp.trace(S_0[0]):.6f} (Should be ~0)")
        
        # 2. Finite Difference Check
        # Verify that S_11 approx (Psi(E + eps) - Psi(E)) / eps
        print("\nChecking Finite Difference vs Analytical Stress...")
        key = jax.random.PRNGKey(42)
        E_rnd = jax.random.normal(key, (1, 3, 3)) * 0.01 
        # Symmetrize
        E_rnd = 0.5 * (E_rnd + E_rnd.transpose(0, 2, 1))
        
        # Analytical prediction
        _, S_ana = self._predict_batch(self.params, E_rnd, vf_0, self.model.apply)
        
        # Numerical gradient
        eps = 1e-5
        E_p = E_rnd.at[0, 0, 0].add(eps)
        psi_p, _ = self._predict_batch(self.params, E_p, vf_0, self.model.apply)
        psi_orig, _ = self._predict_batch(self.params, E_rnd, vf_0, self.model.apply)
        
        num_S11 = (psi_p - psi_orig) / eps
        ana_S11 = S_ana[0, 0, 0]
        
        print(f"  Num S11: {num_S11[0,0]:.6f}")
        print(f"  Ana S11: {ana_S11:.6f}")
        print(f"  Diff:    {abs(num_S11[0,0] - ana_S11):.2e}")
