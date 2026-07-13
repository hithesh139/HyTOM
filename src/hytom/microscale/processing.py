
import os
import glob
import logging
import numpy as np
import meshio
from typing import Tuple, Optional, Dict, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Handles processing, cleaning, and inspection of voxel homogenization data.
    """
    
    # Mapping of Standard Deformation Modes to (row, col) indices
    # Used for extracting specific Stress/Strain components for plotting/analysis
    MODE_COMPONENTS = {
        0: (0, 0),  # 00_Uniaxial_Tension_X
        1: (1, 1),  # 01_Uniaxial_Tension_Y
        2: (2, 2),  # 02_Uniaxial_Tension_Z
        3: (0, 0),  # 03_Uniaxial_Compression_X
        4: (1, 1),  # 04_Uniaxial_Compression_Y
        5: (2, 2),  # 05_Uniaxial_Compression_Z
        6: (0, 1),  # 06_Simple_Shear_XY
        7: (1, 2),  # 07_Simple_Shear_YZ
        8: (2, 0),  # 08_Simple_Shear_ZX
        9: (1, 0),  # 09_Simple_Shear_YX
        10: (2, 1), # 10_Simple_Shear_ZY
        11: (0, 2), # 11_Simple_Shear_XZ
    }
    
    def __init__(self, input_dir: str, mesh_dir: str, output_base_dir: Optional[str] = None):
        """
        Initialize the DataProcessor.

        Args:
            input_dir: Directory containing raw .npz files (e.g., "../bcc_25")
            mesh_dir: Directory containing mesh files (e.g., "../bcc_25_mesh")
            output_base_dir: Base directory for output. If None, defaults to Model_{Type}_{Res} inside current dir.
        """
        self.input_dir = input_dir
        self.mesh_dir = mesh_dir
        
        # Derive Metadata from input_dir path
        # Expected formats: 
        # 1. ".../lattice_25/homogenization_data/raw_data" (HPC structure)
        # 2. ".../lattice_25" (Direct structure)
        try:
            path_parts = os.path.normpath(input_dir).split(os.sep)
            
            # If the last part is a generic organizational name, look higher up
            lattice_part = "unknown"
            for part in reversed(path_parts):
                if part not in ["raw_data", "processed_data", "homogenization_data", "data"]:
                    lattice_part = part
                    break
            
            # Extract type and resolution (e.g., bcc_25 -> bcc, 25)
            # Handle both '_' and '-' as separators
            parts = lattice_part.replace("-", "_").split("_")
            if len(parts) >= 2:
                # The resolution is typically the last part if it's numeric
                if parts[-1].isdigit():
                    self.res = parts[-1]
                    self.mesh_type = "_".join(parts[:-1])
                else:
                    self.mesh_type = parts[0]
                    self.res = parts[1]
            else:
                self.mesh_type = lattice_part
                self.res = "unknown"
        except Exception:
            self.mesh_type = "unknown"
            self.res = "unknown"
            
        if output_base_dir:
            self.output_dir = output_base_dir
        else:
            self.output_dir = f"Model_{self.mesh_type}_{self.res}"
            
        self.plot_dir = os.path.join(self.output_dir, "plots")
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)
        
        # Cache for mesh metadata (vf, t)
        self.mesh_info_cache = {}
        
        # In-memory storage for current dataset
        self.current_data = {}

    def compute_green_lagrange_strain(self, F: np.ndarray) -> np.ndarray:
        """
        Compute Green-Lagrange strain tensor E = 0.5 * (F^T F - I).
        Args:
            F: (..., 3, 3) deformation gradient
        Returns:
            E: (..., 3, 3) strain
        """
        I = np.eye(3)
        # C = F^T F. For batched: transpose last two dims.
        F_T = np.swapaxes(F, -1, -2)
        C = np.matmul(F_T, F)
        E = 0.5 * (C - I)
        return E

    def _get_mesh_metadata(self, mesh_file: str) -> Tuple[float, float]:
        """
        Extract Volume Fraction and Thickness from a mesh file.
        
        Args:
            mesh_file: Path to .xdmf mesh file.
            
        Returns:
            vf: Volume Fraction
            t: Thickness
        """
        # 1. Parse Thickness from filename (e.g. bcc_3.000_20.0_...)
        try:
            base = os.path.basename(mesh_file)
            # format: type_thickness_...
            # Example: bcc_0.300_20.0_...
            # Example: simple_cubic_0.300_20.0_...
            parts = base.split("_")
            
            # Robust Search: The first part that can be converted to float is likely the thickness
            t = 0.0
            for p in parts:
                try:
                    t = float(p)
                    # We found the thickness, stop searching
                    break
                except ValueError:
                    continue
        except Exception:
            t = 0.0
            
        # 2. Compute Volume Fraction from mesh cells
        try:
            # Try to parse resolution from filename first (e.g. ..._25_voxel)
            try:
                # assuming format ..._RES_voxel
                parts = mesh_file.split("_")
                res_str = parts[-2]
                res = int(res_str)
            except:
                res = 25 # Default fallback
            
            mesh = meshio.read(mesh_file)
            cells = next((b.data for b in mesh.cells if b.type == "hexahedron"), mesh.cells_dict.get('hexahedron'))
            
            if cells is not None:
                curr_n_elements = cells.shape[0]
                total_elements = res**3
                vf = curr_n_elements / total_elements
            else:
                vf = 0.0
        except Exception as e:
            logger.warning(f"Failed to read mesh {mesh_file} for VF calculation: {e}")
            vf = 0.0
            
        return vf, t

    def _get_metadata_for_sample(self, fpath: str) -> Tuple[float, float]:
        """
        Get metadata (VF, T) for a given sample file, using caching.
        
        Args:
            fpath: Path to the .npz data file.
            
        Returns:
            vf: Volume Fraction
            t: Thickness
        """
        # Assume folder structure: .../bcc_3.000_20.0_1x1x1_25_voxel/file.npz
        mesh_folder_name = os.path.basename(os.path.dirname(fpath))
        
        if mesh_folder_name in self.mesh_info_cache:
            return self.mesh_info_cache[mesh_folder_name]
            
        # Parse thickness directly from the folder name
        t = 0.0
        try:
            parts = mesh_folder_name.split("_")
            for p in parts:
                try:
                    t = float(p)
                    break
                except ValueError:
                    continue
        except Exception:
            pass
        
        # Look for mesh file
        # Try exact match first
        mesh_path = os.path.join(self.mesh_dir, mesh_folder_name + ".xdmf")
        if not os.path.exists(mesh_path):
            mesh_path = os.path.join(self.mesh_dir, mesh_folder_name + ".vtk")
            
        vf = 0.0
        if not os.path.exists(mesh_path):
             # Try without 'voxel' suffix or other variations if needed
             # For now, just warn.
             # logger.warning(f"Mesh file not found: {mesh_path}. Using defaults (0,0).")
             pass
        else:
            vf, _ = self._get_mesh_metadata(mesh_path)
            
        self.mesh_info_cache[mesh_folder_name] = (vf, t)
        return vf, t

    def process_data(self):
        """
        Reads all .npz files, computes Strain, adds metadata (VF,   T), adds Zero Strain sample.
        Stores result in self.current_data.
        """
        logger.info(f"Scanning for .npz files in {self.input_dir}...")
        pattern = os.path.join(self.input_dir, "**", "*.npz")
        all_files = sorted(glob.glob(pattern, recursive=True))
        
        # Exclude common processed data filenames to prevent data duplication
        # (e.g., if a previous run's output is in a subdirectory of the input_dir)
        PROCESSED_KEYWORDS = ["training_data.npz", "processed_data", "Model_"]
        files = [
            f for f in all_files 
            if not any(kw in f for kw in PROCESSED_KEYWORDS)
        ]
        
        if not files:
            logger.warning(f"No valid raw .npz files found in {self.input_dir} (recursive=True)")
            if len(all_files) > len(files):
                logger.info(f"Note: {len(all_files) - len(files)} files were excluded as potential processed data.")
            return self

        logger.info(f"Found {len(files)} files. Processing...")
        
        data_lists = {
            'F': [], 'PK1': [], 'PK2': [], 'Cauchy': [],
            'Psi': [], 'J': [], 'vf': [], 't': [], 'E': [], 'mode': []
        }
        
        total_points = 0
        
        for i, fpath in enumerate(files):
            try:
                raw = np.load(fpath)
                if 'F' not in raw:
                    continue
                    
                F = raw['F']
                N = F.shape[0]
                
                # Helper to reshape/broadcast arrays to (N, ...)
                def get_arr(key, shape_suffix, default_val=0.0):
                    if key in raw:
                        val = raw[key]
                        if val.ndim == 0: val = np.full((N,) + shape_suffix, val)
                        elif val.shape == shape_suffix: val = np.full((N,) + shape_suffix, val)
                        elif val.ndim == 1 and shape_suffix == (1,): val = val.reshape(N, 1)
                        return val
                    return np.full((N,) + shape_suffix, default_val)

                PK1 = get_arr('PK1', (3,3))
                PK2 = get_arr('PK2', (3,3))
                Cauchy = get_arr('Cauchy', (3,3))
                Psi = get_arr('Psi', (1,))
                J = get_arr('J', (1,))
                
                # Metadata
                vf_scalar, t_scalar = self._get_metadata_for_sample(fpath)
                
                # Parse Mode ID
                try:
                    base = os.path.basename(fpath)
                    if "_mode_" in base:
                        mode_str = base.split("_mode_")[1].split("_")[0]
                        mode_id = int(mode_str)
                    else:
                        mode_id = -1
                except:
                    mode_id = -1
                    
                vf_arr = np.full((N, 1), vf_scalar)
                t_arr = np.full((N, 1), t_scalar)
                mode_arr = np.full((N, 1), mode_id)
                
                # Compute E
                E = self.compute_green_lagrange_strain(F)
                
                # Unit Conversion (Keep raw units as per user request)
                # for arr in [PK1, PK2, Cauchy, Psi]:
                #     arr /= 1e6
                    
                # --- Local Data Cleaning ---
                # 1. Sort by Strain Norm
                E_norm = np.linalg.norm(E, axis=(1, 2))
                sort_idx = np.argsort(E_norm)
                
                # Apply Sort
                F = F[sort_idx]; PK1 = PK1[sort_idx]; PK2 = PK2[sort_idx]; Cauchy = Cauchy[sort_idx]
                Psi = Psi[sort_idx]; J = J[sort_idx]; vf_arr = vf_arr[sort_idx]; t_arr = t_arr[sort_idx]; E = E[sort_idx]; mode_arr = mode_arr[sort_idx]
                
                # 2. Filter duplicate/plateau points
                valid_indices = [0]
                if N > 1:
                    last_valid = 0
                    for k in range(1, N):
                        dE_k = np.linalg.norm(E[k] - E[last_valid])
                        if dE_k < 1e-6: continue
                        dSigma_k = np.linalg.norm(Cauchy[k] - Cauchy[last_valid])
                        if dSigma_k < 1e-3 and dE_k > 1e-4: continue
                        valid_indices.append(k)
                        last_valid = k

                idx = np.array(valid_indices)
                F = F[idx]; PK1 = PK1[idx]; PK2 = PK2[idx]; Cauchy = Cauchy[idx]
                Psi = Psi[idx]; J = J[idx]; vf_arr = vf_arr[idx]; t_arr = t_arr[idx]; E = E[idx]; mode_arr = mode_arr[idx]
                    
                # --- Add Zero Strain Sample ---
                F_zero = np.eye(3).reshape(1, 3, 3)
                zeros_33 = np.zeros((1, 3, 3))
                zeros_1 = np.zeros((1, 1))
                ones_1 = np.ones((1, 1))
                
                v_0 = np.array([[vf_scalar]])
                t_0 = np.array([[t_scalar]])
                m_0 = np.array([[mode_id]])

                def add_zero(arr, z_val): return np.concatenate([z_val, arr], axis=0)
                
                F = add_zero(F, F_zero)
                PK1 = add_zero(PK1, zeros_33)
                PK2 = add_zero(PK2, zeros_33)
                Cauchy = add_zero(Cauchy, zeros_33)
                Psi = add_zero(Psi, zeros_1)
                J = add_zero(J, ones_1)
                vf_arr = add_zero(vf_arr, v_0)
                t_arr = add_zero(t_arr, t_0)
                E = add_zero(E, zeros_33)
                mode_arr = add_zero(mode_arr, m_0)

                # Append
                data_lists['F'].append(F)
                data_lists['PK1'].append(PK1)
                data_lists['PK2'].append(PK2)
                data_lists['Cauchy'].append(Cauchy)
                data_lists['Psi'].append(Psi)
                data_lists['J'].append(J)
                data_lists['vf'].append(vf_arr)
                data_lists['t'].append(t_arr)
                data_lists['E'].append(E)
                data_lists['mode'].append(mode_arr)
                
                total_points += len(F)
                
                if (i+1) % 100 == 0:
                    logger.info(f"  Processed {i+1}/{len(files)}...")
                
            except Exception as e:
                logger.error(f"Error reading {fpath}: {e}")

        if total_points == 0:
            logger.warning(f"No valid data collected from {len(files)} files found.")
            return self

        logger.info(f"Concatenating {total_points} samples...")
        self.current_data = {k: np.concatenate(v, axis=0) for k, v in data_lists.items()}
        logger.info("Data loaded into memory.")
        return self

    def save_data(self, filename: str):
        """Saves current in-memory data to a file."""
        if not self.current_data:
            logger.warning("No data to save.")
            return

        filepath = os.path.join(self.output_dir, filename)
        logger.info(f"Saving data to {filepath}...")
        np.savez(filepath, **self.current_data)
        logger.info("Save complete.")

    def load_data(self, filename: str):
        """Loads data from file into memory."""
        filepath = os.path.join(self.output_dir, filename)
        if not os.path.exists(filepath):
            logger.error(f"File {filepath} not found.")
            return self
            
        logger.info(f"Loading data from {filepath}...")
        loaded = np.load(filepath)
        self.current_data = {k: loaded[k] for k in loaded.files}
        logger.info(f"Loaded {len(self.current_data['F'])} samples.")
        return self

    def clean_data(self, method: str = 'iqr', threshold: float = 20.0):
        """Cleans the in-memory data by removing outliers."""
        if not self.current_data:
            logger.warning("No data to clean.")
            return self

        data = self.current_data
        F = data['F']; Psi = data['Psi']
        
        Stress = data.get('Cauchy', data.get('PK1', np.zeros_like(F)))
        stress_norms = np.linalg.norm(Stress, axis=(1, 2))
        logger.info(f"Cleaning (Global {method})... Initial: {len(F)}")
        
        mask = np.ones(len(F), dtype=bool)
        
        # 0. Filter NaNs/Infs
        valid_vals = np.isfinite(Psi.flatten()) & np.isfinite(stress_norms)
        mask = mask & valid_vals
        
        valid_psi = Psi.flatten()[mask]
        valid_stress = stress_norms[mask]
        
        if len(valid_psi) == 0:
            logger.warning("No valid data left after NaN check.")
            return self
        
        if method == 'iqr':
            def get_upper(arr):
                q1, q3 = np.percentile(arr, [25, 75])
                return q3 + threshold * (q3 - q1)
            
            limit_psi = get_upper(valid_psi)
            limit_stress = get_upper(valid_stress)
            mask = mask & (Psi.flatten() < limit_psi) & (stress_norms < limit_stress)
            
        elif method == 'absolute':
            val = threshold if threshold > 0 else 1e9
            mask = (Psi.flatten() < val) & (stress_norms < val)
            
        kept_count = np.sum(mask)
        logger.info(f"  Kept {kept_count} ({np.mean(mask)*100:.1f}%)")
        
        self.current_data = {k: v[mask] for k, v in data.items() if len(v) == len(F)}
        return self

    def clean_data_per_mode(self, threshold: float = 3.0):
        """Filters outliers independently for each loading mode using IQR."""
        if not self.current_data:
            logger.warning("No data to clean.")
            return self

        logger.info("Cleaning (Per Mode)...")
        data = self.current_data
        Psi = data['Psi'].flatten()
        Cauchy = data['Cauchy']
        mode = (data['mode'] if 'mode' in data else np.zeros(len(Psi))).flatten()

        initial_count = len(Psi)
        valid_mask = np.isfinite(Psi) & np.isfinite(Cauchy).all(axis=(1,2))
        unique_modes = np.unique(mode)
        kept_indices = []
        
        for m in unique_modes:
            mode_mask = (mode == m) & valid_mask
            indices = np.where(mode_mask)[0]
            if len(indices) == 0: continue
                
            sub_psi = Psi[indices]
            sub_cauchy = Cauchy[indices].reshape(len(indices), -1)
            sub_stress_norm = np.linalg.norm(sub_cauchy, axis=1) 
            
            Q1_psi, Q3_psi = np.percentile(sub_psi, [25, 75])
            upper_psi = Q3_psi + threshold * (Q3_psi - Q1_psi)
            
            Q1_s, Q3_s = np.percentile(sub_stress_norm, [25, 75])
            upper_s = Q3_s + threshold * (Q3_s - Q1_s)
            
            keep_local = (sub_psi <= upper_psi) & (sub_stress_norm <= upper_s)
            kept_indices.extend(indices[keep_local])

        kept_indices = np.array(sorted(kept_indices))
        final_count = len(kept_indices)
        self.current_data = {k: v[kept_indices] for k, v in data.items() if len(v) == initial_count}
        logger.info(f"  Total Kept: {final_count} ({final_count/initial_count:.1%})")
        return self

    def filter_by_J(self, min_J: float = 0.7, max_J: float = 2.0):
        """Filters the dataset to keep samples with Jacobian determinant (J) within [min_J, max_J]."""
        if not self.current_data:
            logger.warning("No data to filter.")
            return self

        logger.info(f"Filtering by J [{min_J}, {max_J}]...")
        data = self.current_data
        J = data['J'].flatten()
        initial_count = len(J)
        mask = (J >= min_J) & (J <= max_J)
        kept_count = np.sum(mask)
        
        if kept_count == 0:
            logger.warning("No samples kept after J filtering!")
            return self

        self.current_data = {k: v[mask] for k, v in data.items() if len(v) == initial_count}
        logger.info(f"  Kept: {kept_count} ({kept_count/initial_count:.1%})")
        return self

    def inspect_data(self, data_file=None):
        """Inspects the current data or a file."""
        if data_file:
            if not os.path.exists(data_file):
                logger.error(f"Data path {data_file} not found.")
                return
            data = np.load(data_file)
        else:
            if not self.current_data: return
            data = self.current_data

        try:
            vf, E, Psi = data['vf'], data['E'], data['Psi']
            t = data['t'] if 't' in data else np.zeros_like(vf)
            
            logger.info(f"Total Samples: {len(E)}")
            logger.info(f"Psi Mean: {np.mean(Psi):.4f}, Std: {np.std(Psi):.4f}")
            logger.info(f"Thickness Mean: {np.mean(t):.4f}")
        except Exception as e:
            logger.error(f"Error inspecting data: {e}")

    def get_mode_data(self, mode_id: int) -> Dict[str, np.ndarray]:
        """
        Extract Stress (Cauchy) and Strain (E) components relevant to a specific loading mode.
        
        Args:
            mode_id: The ID of the loading mode.
            
        Returns:
            Dictionary with 'strain', 'stress', 'vf', and 't' components filtered by mode.
        """
        if not self.current_data:
            return {}

        row, col = self.MODE_COMPONENTS.get(mode_id, (0, 0))
        mask = (self.current_data['mode'].flatten() == mode_id)
        
        if not np.any(mask):
            return {}

        return {
            'strain': self.current_data['E'][mask, row, col],
            'stress': self.current_data['Cauchy'][mask, row, col],
            'vf': self.current_data['vf'][mask].flatten(),
            't': self.current_data['t'][mask].flatten()
        }

    def calculate_initial_stiffness(self, mode_id: int) -> List[Dict]:
        """
        Calculate the initial stiffness (E*) for each unique volume fraction/sample in the current mode.
        
        Args:
            mode_id: The ID of the loading mode.
            
        Returns:
            List of dictionaries containing 'vf', 'E_star', and 'mesh_name'.
        """
        if not self.current_data:
            return []

        row, col = self.MODE_COMPONENTS.get(mode_id, (0, 0))
        
        # We need to loop over samples because current_data is concatenated
        results = []
        
        # Instead of generic concatenation, let's group by volume fraction (approximation for mesh identity)
        # Note: In a production setting, storing the mesh_id/name per point would be better.
        vfs = self.current_data['vf'].flatten()
        unique_vfs = np.unique(vfs)
        
        for vf in unique_vfs:
            mask = (vfs == vf) & (self.current_data['mode'].flatten() == mode_id)
            if not np.any(mask):
                continue
            
            # Extract points for this specific mesh/VF and mode
            e_comp = self.current_data['E'][mask, row, col]
            s_comp = self.current_data['Cauchy'][mask, row, col]
            
            # Sort by strain to find initial slope
            sort_idx = np.argsort(np.abs(e_comp))
            e_sorted = e_comp[sort_idx]
            s_sorted = s_comp[sort_idx]
            
            # Use first non-zero point
            if len(e_sorted) > 0:
                # Find first point with significant strain
                valid = np.where(np.abs(e_sorted) > 1e-8)[0]
                if len(valid) > 0:
                    idx = valid[0]
                    E_star = abs(s_sorted[idx] / e_sorted[idx])
                else:
                    E_star = 0.0
            else:
                E_star = 0.0
                
            results.append({
                'vf': vf,
                'E_star': E_star,
                'mesh_type': self.mesh_type
            })
            
        return results
