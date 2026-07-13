
import os
import numpy as np
import jax.numpy as jnp
from typing import Dict, Any, Tuple

class HomogenizationDataset:
    """
    Manages loading, normalization, and splitting of RVE homogenization data.
    
    Attributes:
        data_path (str): Path to the source .npz file.
        stats (Dict): Computes statistics for normalization (min, max, scale).
        data (Dict): The processed and normalized dataset.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.stats: Dict[str, Any] = {}
        self.data: Dict[str, Any] = {}
        
        if os.path.exists(data_path):
            self.load_and_process()
        else:
            raise FileNotFoundError(f"Data path {data_path} not found.")

    def load_and_process(self):
        """
        Loads the .npz file, computes normalization constants, and scales the data.
        """
        print(f"Loading data from {self.data_path}...")
        raw = np.load(self.data_path)
        
        # 1. Extract Raw Data
        E = raw['E']        # Shape (N, 3, 3)
        vf = raw['vf']      # Shape (N,) or (N, 1)
        if vf.ndim == 1: vf = vf[:, None]
        Psi = raw['Psi'].reshape(-1, 1)
        
        # Handle Stress (Prefer PK2, fallback to Cauchy)
        if 'PK2' in raw:
            S = raw['PK2']
        else:
            S = raw['Cauchy']
            
        # 2. Compute Statistics
        self.stats['E_scale'] = float(np.max(np.abs(E)))
        
        # Standardize vf to [0, 1] for global consistency
        self.stats['vf_min'] = 0.0
        self.stats['vf_range'] = 1.0
        
        self.stats['Psi_min'] = float(np.min(Psi))
        # Add epsilon to avoid divide by zero if constant
        self.stats['Psi_range'] = float(np.max(Psi) - np.min(Psi)) + 1e-8
        
        # 3. Apply Normalization
        E_scaled = E / self.stats['E_scale']
        # E_scaled = E  # Experiment: Don't scale E if it's already small strains? 
        # No, for NN stability usually scale inputs to ~O(1)
        
        vf_scaled = (vf - self.stats['vf_min']) / self.stats['vf_range']
        Psi_scaled = (Psi - self.stats['Psi_min']) / self.stats['Psi_range']
        
        # 4. Consistent Stress Scaling
        # Relationship: S_dim = d(Psi_dim) / d(E_dim)
        # S_nd = S_dim * (E_scale / Psi_range)
        stress_factor = self.stats['E_scale'] / self.stats['Psi_range']
        S_scaled = S * stress_factor
        
        self.data = {
            'E': E_scaled,
            'vf': vf_scaled,
            'Psi': Psi_scaled,
            'S': S_scaled,
            'Cauchy': S_scaled # Alias for plotting compatibility
        }

        # Preserve extra keys for diagnostics (mode, t, F, PK1, PK2, etc.)
        for key in raw.files:
            if key not in ['E', 'vf', 'Psi', 'S', 'PK2', 'Cauchy'] and key not in self.data:
                self.data[key] = raw[key]

        print(f"Loaded {len(E)} samples. Strain Scale: {self.stats['E_scale']:.4e}")

    def get_train_test_split(self, split_ratio=0.8, seed=42) -> Tuple[Dict, Dict]:
        """
        Splits the dataset into training and testing subsets.
        
        Returns:
            Tuple[Dict, Dict]: (Train Data, Test Data)
        """
        N = self.data['E'].shape[0]
        indices = np.arange(N)
        np.random.seed(seed)
        np.random.shuffle(indices)
        
        split = int(N * split_ratio)
        train_idx, test_idx = indices[:split], indices[split:]
        
        def subset(idx):
            return {
                'E': jnp.array(self.data['E'][idx]),
                'vf': jnp.array(self.data['vf'][idx]),
                'Psi': jnp.array(self.data['Psi'][idx]),
                'S': jnp.array(self.data['S'][idx])
            }
        return subset(train_idx), subset(test_idx)
