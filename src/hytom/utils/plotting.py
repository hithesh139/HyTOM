import os
import numpy as np
import matplotlib.pyplot as plt
import logging
import warnings
from typing import Dict, Optional, Any, List, Tuple

# Configure logging
logger = logging.getLogger(__name__)

# Suppress annoying warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
try:
    from optuna.exceptions import ExperimentalWarning
    warnings.filterwarnings("ignore", category=ExperimentalWarning)
except ImportError:
    pass

# --- Dependencies Check ---
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    logger.warning("Plotly not found. Interactive plotting will be disabled.")

try:
    import optuna.visualization as opt_vis
    import optuna.visualization.matplotlib as opt_vis_plt
    HAS_OPTUNA_VIS = True
except ImportError:
    HAS_OPTUNA_VIS = False

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

# --- Global Style & Colors ---
# Modern, high-contrast palette
HYTOM_COLORS = [
    '#003f5c', # Deep Navy
    '#d45087', # Pink/Magenta
    '#f95d6a', # Coral/Red
    '#ff7c43', # Orange
    '#ffa600', # Gold
    '#665191', # Purple
    '#2f4b7c', # Steel Blue
    '#a05195'  # Orchid
]

def setup_publication_style(font_size: int = 12):
    """Sets up professional Matplotlib style for publish-quality plots (Times New Roman / STIX)."""
    plt.rcParams.update({
        "text.usetex": False, 
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": font_size,
        "axes.labelsize": font_size + 2,
        "axes.titlesize": font_size + 2,
        "legend.fontsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "axes.grid": False, # Strictly no gridlines
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.format": "png",
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.prop_cycle": plt.cycler(color=HYTOM_COLORS),
        "axes.spines.top": False, # Clean publication spines
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "figure.max_open_warning": 100,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
    })

def _save_and_show(plot_dir: Optional[str], filename: str, save: bool = True, is_plotly: bool = False, fig: Any = None):
    """Internal helper to handle saving and displaying plots."""
    if save and plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        path = os.path.join(plot_dir, filename)
        if is_plotly and fig:
            fig.write_html(path)
        else:
            plt.savefig(path, dpi=300, bbox_inches='tight')
    
    if is_plotly and fig:
        pass # fig.show() disabled to prevent opening plots
    else:
        # plt.show() disabled to prevent opening interactive windows
        plt.close()

# --- Microscale & Data Quality Plotting Utilities ---

def plot_sampling_density_2d(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "sampling_density"):
    """Visualizes the coverage of the Design Space (Thickness vs Volume Fraction)."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_sampling_density_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_sampling_density_static(data, plot_dir, save, f"{filename}.png")

def _plot_sampling_density_static(data, plot_dir, save, filename):
    setup_publication_style()
    vf = data['vf'].flatten()
    t = data['t'].flatten()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(t, vf, gridsize=20, cmap='YlGnBu', mincnt=1)
    ax.set_xlabel(r"Thickness $t$ [mm]"); ax.set_ylabel(r"Volume Fraction $\rho$")
    ax.set_title("Design Space Sampling Density")
    cb = plt.colorbar(hb); cb.set_label('Count')
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_sampling_density_interactive(data, plot_dir, save, filename):
    vf, t = data['vf'].flatten(), data['t'].flatten()
    df = pd.DataFrame({'VF': vf, 'Thickness': t})
    fig = px.density_heatmap(df, x="Thickness", y="VF", title="Interactive Sampling Density", 
                              marginal_x="histogram", marginal_y="histogram", nbinsx=25, nbinsy=25)
    fig.update_layout(template="plotly_white")
    _save_and_show(plot_dir, filename, save, is_plotly=True, fig=fig)

def plot_physical_sanity_checks(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "sanity_checks"):
    """Composite diagnostic plot to catch non-physical samples."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_physical_sanity_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_physical_sanity_static(data, plot_dir, save, f"{filename}.png")

def _plot_physical_sanity_static(data, plot_dir, save, filename):
    setup_publication_style()
    J, psi = data['J'].flatten(), data['Psi'].flatten()
    E_norm = np.linalg.norm(data['E'], axis=(1, 2))
    stress_norm = np.linalg.norm(data['Cauchy'], axis=(1, 2))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # J vs Strain (Compression Limit Check)
    axes[0].scatter(E_norm[:5000], J[:5000], s=3, alpha=0.4, color=HYTOM_COLORS[0])
    axes[0].axhline(1.0, color='red', linestyle='--', alpha=0.5)
    axes[0].set_xlabel(r"$\|E\|$"); axes[0].set_ylabel(r"Jacobian $J$")
    axes[0].set_title("Volumetric Integrity (J vs Strain)")
    
    # Psi vs J (Energy Balance)
    axes[1].scatter(J[:5000], psi[:5000], s=3, alpha=0.4, color=HYTOM_COLORS[1])
    axes[1].set_xlabel(r"Jacobian $J$"); axes[1].set_ylabel(r"$\Psi$ [MPa]")
    axes[1].set_title("Energy vs Volume Change")
    
    # Stress vs Energy (Stiffness Distribution)
    axes[2].scatter(psi[:5000], stress_norm[:5000], s=3, alpha=0.4, c=data['vf'].flatten()[:5000], cmap='viridis')
    axes[2].set_xlabel(r"$\Psi$ [MPa]"); axes[2].set_ylabel(r"$\|\sigma\|$ [MPa]")
    axes[2].set_title("Response Consistency (Stress vs Energy)")
    
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_physical_sanity_interactive(data, plot_dir, save, filename):
    J, psi, vf = data['J'].flatten(), data['Psi'].flatten(), data['vf'].flatten()
    stress_norm = np.linalg.norm(data['Cauchy'], axis=(1, 2))
    df = pd.DataFrame({'J': J, 'Psi': psi, 'VF': vf, 'StressNorm': stress_norm})
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=("J vs Energy (Color by VF)", "Stress vs Energy"))
    fig.add_trace(go.Scatter(x=J[:5000], y=psi[:5000], mode='markers', marker=dict(color=vf[:5000], size=4), name="J-Psi"), row=1, col=1)
    fig.add_trace(go.Scatter(x=psi[:5000], y=stress_norm[:5000], mode='markers', marker=dict(color=vf[:5000], size=4), name="Psi-Stress"), row=1, col=2)
    fig.update_layout(title="Interactive Physical Diagnostics", template="plotly_white")
    _save_and_show(plot_dir, filename, save, is_plotly=True, fig=fig)


def plot_dataset_distributions(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "distributions"):
    """Plots distributions of Volume Fraction and Thickness."""
    if data is None: return
    
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_dataset_distributions_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_dataset_distributions_static(data, plot_dir, save, f"{filename}.png")

def _plot_dataset_distributions_static(data, plot_dir, save, filename):
    setup_publication_style()
    vf = data['vf'].flatten()
    t = data['t'].flatten() if 't' in data else np.zeros_like(vf)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Volume Fraction
    vf_bins = np.arange(np.floor(vf.min()*10)/10, np.ceil(vf.max()*10)/10 + 0.05, 0.1)
    axes[0].hist(vf, bins=vf_bins, alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[0].set_xlabel(r"Volume Fraction $\rho$")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Density Distribution")

    # Thickness
    t_bins = np.arange(np.floor(t.min()), np.ceil(t.max()) + 1)
    axes[1].hist(t, bins=t_bins, alpha=0.8, color='#D64045', edgecolor='black', linewidth=0.5)
    axes[1].set_xlabel(r"Thickness $t$ [mm]")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Thickness Distribution")

    # Scatter
    axes[2].scatter(t, vf, alpha=0.6, s=15, c=vf, cmap='viridis', edgecolors='none')
    axes[2].set_xlabel(r"Thickness $t$")
    axes[2].set_ylabel(r"Volume Fraction $\rho$")
    axes[2].set_title("Geometric Correlation")

    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_dataset_distributions_interactive(data, plot_dir, save, filename):
    vf = data['vf'].flatten()
    t = data['t'].flatten() if 't' in data else np.zeros_like(vf)
    
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Density Distribution", "Thickness Distribution", "Geometric Correlation"))
    
    fig.add_trace(go.Histogram(x=vf, nbinsx=10, name="Density", marker_color=HYTOM_COLORS[0]), row=1, col=1)
    fig.add_trace(go.Histogram(x=t, nbinsx=10, name="Thickness", marker_color=HYTOM_COLORS[1]), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=vf, mode='markers', marker=dict(color=vf, colorscale='Viridis', size=6), name="Correlation"), row=1, col=3)
    
    fig.update_layout(title_text="Dataset Geometric Distributions", template="plotly_white", showlegend=False)
    
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_loading_modes(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "loading_modes"):
    """Visualizes the distribution of loading modes."""
    if data is None: return
    
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_loading_modes_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_loading_modes_static(data, plot_dir, save, f"{filename}.png")

def _plot_loading_modes_static(data, plot_dir, save, filename):
    setup_publication_style()
    mode = data['mode'].flatten()
    unique, counts = np.unique(mode, return_counts=True)
    mode_labels = [f"Mode {int(m)}" for m in unique]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(mode_labels, counts, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel("Number of Samples")
    ax.set_title("Dataset Loading Mode Coverage")
    ax.set_xticks(np.arange(len(mode_labels)))
    ax.set_xticklabels(mode_labels, rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_loading_modes_interactive(data, plot_dir, save, filename):
    mode = data['mode'].flatten()
    unique, counts = np.unique(mode, return_counts=True)
    mode_labels = [f"Mode {int(m)}" for m in unique]
    
    fig = go.Figure(data=[go.Bar(x=mode_labels, y=counts, marker_color=HYTOM_COLORS[0])])
    fig.update_layout(title="Dataset Loading Mode Coverage", template="plotly_white", xaxis_title="Mode", yaxis_title="Samples")
    
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_target_distributions(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "target_distributions"):
    """Plots distributions of target variables: Energy Density and Stress Norm."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_target_distributions_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_target_distributions_static(data, plot_dir, save, f"{filename}.png")

def _plot_target_distributions_static(data, plot_dir, save, filename):
    setup_publication_style()
    psi = data['Psi'].flatten()
    stress_norm = np.linalg.norm(data['Cauchy'], axis=(1, 2))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(psi, bins=30, alpha=0.8, color='#4E9F3D', edgecolor='black', linewidth=0.5)
    axes[0].set_xlabel(r"Energy Density $\Psi$ [MPa]")
    axes[0].set_title("Energy Distribution")
    axes[0].set_yscale('log')
    
    axes[1].hist(stress_norm, bins=30, alpha=0.8, color='#F4A261', edgecolor='black', linewidth=0.5)
    axes[1].set_xlabel(r"Stress Norm $||\sigma||$ [MPa]")
    axes[1].set_title("Stress Magnitude Distribution")
    axes[1].set_yscale('log')

    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_target_distributions_interactive(data, plot_dir, save, filename):
    psi = data['Psi'].flatten()
    stress_norm = np.linalg.norm(data['Cauchy'], axis=(1, 2))
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Energy (log)", "Stress Norm (log)"))
    fig.add_trace(go.Histogram(x=psi, name="Psi", marker_color=HYTOM_COLORS[2]), row=1, col=1)
    fig.add_trace(go.Histogram(x=stress_norm, name="Stress", marker_color=HYTOM_COLORS[3]), row=1, col=2)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_layout(title="Target Variables Distribution", template="plotly_white")
    
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_correlations(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "correlations.png"):
    """Plots correlations between geometric features and response."""
    if data is None: return
    setup_publication_style()
    vf = data['vf'].flatten()
    psi = data['Psi'].flatten()
    I1 = np.trace(data['E'], axis1=1, axis2=2)
    
    features = {r"$\rho$": vf, r"$\Psi$": psi, r"$I_1(E)$": I1}
    if 't' in data: features[r"$t$"] = data['t'].flatten()
        
    import pandas as pd
    df = pd.DataFrame(features)
    corr = df.corr()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(corr.columns))); ax.set_yticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns); ax.set_yticklabels(corr.columns)
    
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black" if abs(corr.iloc[i,j]) < 0.7 else "white")
    
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_invariant_coverage(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "invariant_coverage"):
    """Plots hexbin or scatter of I1 vs I2 invariants."""
    if data is None: return
    
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_invariant_coverage_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_invariant_coverage_static(data, plot_dir, save, f"{filename}.png")

def _plot_invariant_coverage_static(data, plot_dir, save, filename):
    setup_publication_style()
    F = data['F']
    F_T = np.swapaxes(F, -1, -2)
    C = np.matmul(F_T, F)
    I1 = np.trace(C, axis1=1, axis2=2)
    C_sq = np.matmul(C, C); tr_C_sq = np.trace(C_sq, axis1=1, axis2=2)
    I2 = 0.5 * (I1**2 - tr_C_sq)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(I1, I2, gridsize=50, cmap='viridis', mincnt=1)
    ax.set_xlabel(r"First Invariant $I_1$"); ax.set_ylabel(r"Second Invariant $I_2$")
    ax.set_title("Deformation State Space Coverage")
    cb = plt.colorbar(hb, ax=ax); cb.set_label('count')
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_invariant_coverage_interactive(data, plot_dir, save, filename):
    F = data['F']
    I1 = np.trace(np.matmul(np.swapaxes(F, -1, -2), F), axis1=1, axis2=2)
    C = np.matmul(np.swapaxes(F, -1, -2), F)
    tr_C_sq = np.trace(np.matmul(C, C), axis1=1, axis2=2)
    I2 = 0.5 * (I1**2 - tr_C_sq)
    vf = data['vf'].flatten()
    
    df = pd.DataFrame({'I1': I1, 'I2': I2, 'VF': vf})
    fig = px.scatter(df, x='I1', y='I2', color='VF', opacity=0.5, title="Interactive Invariant Coverage")
    fig.update_layout(template="plotly_white")
    _save_and_show(plot_dir, filename, save, is_plotly=True, fig=fig)

def plot_energy_landscape(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "energy_landscape"):
    """Plots Strain Energy Density (Psi) vs First Invariant (I1)."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_energy_landscape_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_energy_landscape_static(data, plot_dir, save, f"{filename}.png")

def _plot_energy_landscape_static(data, plot_dir, save, filename):
    setup_publication_style()
    F = data['F']
    psi = data['Psi'].flatten()
    mode = data['mode'].flatten() if 'mode' in data else np.zeros_like(psi)
    C = np.matmul(np.swapaxes(F, -1, -2), F)
    I1 = np.trace(C, axis1=1, axis2=2)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    unique_modes = np.unique(mode)
    for i, m in enumerate(unique_modes):
        if m == -1: continue
        idx = np.where(mode == m)[0]
        # Robust sampling to maintain responsive plots
        if len(idx) > 1500: 
            idx = np.random.choice(idx, 1500, replace=False)
        ax.scatter(I1[idx], psi[idx], s=4, alpha=0.4, label=f"Mode {int(m)}", edgecolors='none')
        
    ax.set_xlabel(r"First Invariant $I_1$")
    ax.set_ylabel(r"Strain Energy Density $\Psi$ [MPa]")
    ax.set_title("Macroscopic Energy Landscape", fontsize=14, pad=20)
    
    # Manage dense legend by moving it outside and using multiple columns
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", ncol=3, 
              fontsize=8, frameon=True, title="Loading Modes")
    
    ax.grid(False)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    _save_and_show(plot_dir, filename, save)

def _plot_energy_landscape_interactive(data, plot_dir, save, filename):
    F = data['F']
    psi = data['Psi'].flatten()
    mode = data['mode'].flatten() if 'mode' in data else np.zeros_like(psi)
    I1 = np.trace(np.matmul(np.swapaxes(F, -1, -2), F), axis1=1, axis2=2)
    
    df = {"I1": I1, "Psi": psi, "Mode": [f"Mode {int(m)}" for m in mode]}
    fig = px.scatter(df, x="I1", y="Psi", color="Mode", opacity=0.4, title="Interactive Energy Landscape")
    fig.update_layout(template="plotly_white")
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_sigma_vs_strain(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "sigma_vs_strain"):
    """Plots Cauchy Stress vs Strain."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_sigma_vs_strain_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_sigma_vs_strain_static(data, plot_dir, save, f"{filename}.png")

def _plot_sigma_vs_strain_static(data, plot_dir, save, filename):
    setup_publication_style()
    E11 = data['E'][:, 0, 0]; S11 = data['Cauchy'][:, 0, 0]
    mode = data['mode'].flatten() if 'mode' in data else np.zeros_like(E11)
    vf = data['vf'].flatten() if 'vf' in data else np.zeros_like(E11)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    idx = np.where(mode == 0)[0]
    if len(idx) == 0: return
    
    unique_vf = np.unique(np.round(vf[idx], 3))
    cmap = plt.get_cmap('viridis'); norm = plt.Normalize(vmin=vf.min(), vmax=vf.max())
    
    for curr_vf in unique_vf:
        vf_idx = idx[np.abs(vf[idx] - curr_vf) < 1e-3]
        if len(vf_idx) < 2: continue
        s_idx = np.argsort(E11[vf_idx])
        ax.plot(E11[vf_idx][s_idx], S11[vf_idx][s_idx], color=cmap(norm(curr_vf)), alpha=0.8)
        
    ax.set_xlabel(r"$E_{11}$"); ax.set_ylabel(r"$\sigma_{11}$ [MPa]")
    ax.set_title("Stress-Strain Response (Uniaxial X)")
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, label=r"Volume Fraction $\rho$")
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_sigma_vs_strain_interactive(data, plot_dir, save, filename):
    E11 = data['E'][:, 0, 0]; S11 = data['Cauchy'][:, 0, 0]
    vf = data['vf'].flatten()
    fig = px.scatter(x=E11, y=S11, color=vf, labels={'x': 'Strain E11', 'y': 'Stress S11', 'color': 'VF'}, title="Interactive Stress-Strain")
    fig.update_layout(template="plotly_white")
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_J_distribution(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "J_distribution.png"):
    setup_publication_style()
    J = data['J'].flatten()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(J, bins=50, alpha=0.8, edgecolor='black', color=HYTOM_COLORS[0])
    ax.axvline(1.0, color='red', linestyle='--', label='J=1')
    ax.set_xlabel("Jacobian J"); ax.set_ylabel("Count"); ax.set_title("Jacobian Distribution")
    plt.legend(); plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_psi_vs_J(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "psi_vs_J"):
    """Scatter of Strain Energy Density vs J."""
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_psi_vs_J_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_psi_vs_J_static(data, plot_dir, save, f"{filename}.png")

def _plot_psi_vs_J_static(data, plot_dir, save, filename):
    setup_publication_style()
    J, psi, vf = data['J'].flatten(), data['Psi'].flatten(), data['vf'].flatten()
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(J, psi, c=vf, cmap='viridis', s=6, alpha=0.6)
    plt.colorbar(sc, ax=ax, label=r"$\rho$")
    ax.set_xlabel("Jacobian J"); ax.set_ylabel(r"$\Psi$ [MPa]"); ax.set_title("Psi vs J")
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_psi_vs_J_interactive(data, plot_dir, save, filename):
    J, psi, vf = data['J'].flatten(), data['Psi'].flatten(), data['vf'].flatten()
    fig = px.scatter(x=J, y=psi, color=vf, labels={'x': 'J', 'y': 'Psi', 'color': 'VF'}, title="Interactive Psi vs J")
    fig.update_layout(template="plotly_white")
    if save:
        os.makedirs(plot_dir, exist_ok=True)
        fig.write_html(os.path.join(plot_dir, filename))
    fig.show()

def plot_stress_leakage(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "stress_leakage.png"):
    setup_publication_style()
    mode, Cauchy, E11 = data['mode'].flatten(), data['Cauchy'], data['E'][:, 0, 0]
    idx = np.where(mode == 0)[0]
    if len(idx) == 0: return
    E11_m, C_m = E11[idx], Cauchy[idx]
    
    labels = [r"$\sigma_{22}$", r"$\sigma_{33}$", r"$\sigma_{12}$", r"$\sigma_{13}$", r"$\sigma_{23}$"]
    slices = [(1,1), (2,2), (0,1), (0,2), (1,2)]
    fig, ax = plt.subplots(figsize=(10, 6))
    s_idx = np.argsort(E11_m)
    for (i, j), lbl, col in zip(slices, labels, HYTOM_COLORS[1:]):
        ax.plot(E11_m[s_idx], C_m[:, i, j][s_idx], label=lbl, color=col, alpha=0.7)
    ax.axhline(0, color='black', linestyle='--')
    ax.set_xlabel(r"$E_{11}$"); ax.set_ylabel("Stress [MPa]"); ax.set_title("Stress Leakage (Uniaxial X)")
    ax.legend(ncol=2); plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_stress_norm_vs_vf(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "stress_norm_vs_vf.png"):
    setup_publication_style()
    vf, psi = data['vf'].flatten(), data['Psi'].flatten()
    stress_norm = np.linalg.norm(data['Cauchy'], axis=(1, 2))
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # --- Scatter Plot (Response vs Volume Fraction) ---
    sc = axes[0].scatter(vf, stress_norm, c=psi, cmap='plasma', s=4, alpha=0.4, edgecolors='none')
    cb = plt.colorbar(sc, ax=axes[0])
    cb.set_label(r"Energy Density $\Psi$ [MPa]")
    
    # Add a trend line to highlight mean physics across the density range
    z = np.polyfit(vf, stress_norm, 3)
    p = np.poly1d(z)
    vf_sorted = np.sort(vf)
    axes[0].plot(vf_sorted, p(vf_sorted), "r--", linewidth=1.5, alpha=0.8, label="Mean Trend")
    
    axes[0].set_xlabel(r"Volume Fraction $\rho$")
    axes[0].set_ylabel(r"Stress Norm $\|\sigma\|$ [MPa]")
    axes[0].set_title("Response vs Density Density", fontsize=12)
    axes[0].legend(loc='upper left')
    axes[0].grid(False)
    
    # --- Box Plot (Stiffness Bands) ---
    n_bins = 8; vf_bins = np.linspace(vf.min(), vf.max(), n_bins + 1)
    bin_data = [stress_norm[(vf >= vf_bins[k]) & (vf < vf_bins[k+1])] for k in range(n_bins)]
    
    # Generate human-readable labels for the density bands
    bin_labels = [f"[{vf_bins[k]:.2f}, {vf_bins[k+1]:.2f}]" for k in range(n_bins)]
    
    bp = axes[1].boxplot(bin_data, patch_artist=True, labels=bin_labels, notch=True)
    
    # Stylize boxplots for a more premium look
    for box in bp['boxes']:
        box.set(facecolor='#003f5c', alpha=0.7, linewidth=1)
    for median in bp['medians']:
        median.set(color='#d45087', linewidth=2)
    for whisker in bp['whiskers']:
        whisker.set(color='#333333', linewidth=1, linestyle='--')
        
    axes[1].set_title("Stiffness Distribution by Density Band", fontsize=12)
    axes[1].set_xlabel("Density Range")
    axes[1].set_xticks(np.arange(1, n_bins + 1))
    axes[1].set_xticklabels(bin_labels, rotation=45)
    axes[1].grid(False)
    
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_F11_distribution_per_mode(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "F11_per_mode.png"):
    setup_publication_style()
    F11, mode = data['F'][:, 0, 0], data['mode'].flatten()
    unique_modes = [m for m in np.unique(mode) if m != -1]
    n_modes = len(unique_modes)
    if n_modes == 0: return

    n_cols = min(3, n_modes); n_rows = int(np.ceil(n_modes / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    for i, m in enumerate(unique_modes):
        row, col = divmod(i, n_cols); ax = axes[row][col]
        ax.hist(F11[mode == m], bins=40, alpha=0.8)
        ax.axvline(1.0, color='red', linestyle='--')
        ax.set_title(f"Mode {int(m)}"); ax.set_xlabel(r"$F_{11}$")
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_energy_landscape_per_vf_band(data: Dict[str, np.ndarray], plot_dir: str, save: bool = True, filename: str = "energy_landscape_vf_bands.png", n_bands: int = 4):
    setup_publication_style()
    F, psi, vf = data['F'], data['Psi'].flatten(), data['vf'].flatten()
    I1 = np.trace(np.matmul(np.swapaxes(F, -1, -2), F), axis1=1, axis2=2)
    band_edges = np.percentile(vf, np.linspace(0, 100, n_bands + 1))
    fig, axes = plt.subplots(1, n_bands, figsize=(5 * n_bands, 5), squeeze=False)
    for k in range(n_bands):
        ax = axes[0][k]; mask = (vf >= band_edges[k]) & (vf <= band_edges[k+1])
        ax.scatter(I1[mask][:3000], psi[mask][:3000], s=5, alpha=0.5)
        ax.set_title(fr"$\rho \in [{band_edges[k]:.2f}, {band_edges[k+1]:.2f}]$")
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def plot_comprehensive_stress_strain(data: Dict[str, np.ndarray], plot_dir: str, mode: str = 'publication', 
                                    save: bool = True, filename: str = "stress_strain_grid",
                                    vf_range: Optional[Tuple[float, float]] = None,
                                    modes: Optional[List[int]] = None):
    """
    Plots a grid of stress-strain loading modes.
    
    Args:
        data: Dataset dictionary.
        plot_dir: Directory to save plots.
        mode: 'publication' or 'interactive'.
        save: Whether to save to disk.
        filename: Base filename for the plot.
        vf_range: Optional Tuple (min_vf, max_vf) to filter data.
        modes: Optional List of mode IDs to plot. Defaults to standard 6 modes.
    """
    if data is None: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_comprehensive_stress_strain_interactive(data, plot_dir, save, f"{filename}.html")
    else:
        _plot_comprehensive_stress_strain_static(data, plot_dir, save, f"{filename}.png", vf_range, modes)

def _plot_comprehensive_stress_strain_static(data, plot_dir, save, filename, vf_range, modes):
    setup_publication_style()
    
    # Mode mapping: ID -> ((idx1, idx2), Label)
    MODE_INFO = {
        0: ((0, 0), "Uni-X Tension"),
        1: ((1, 1), "Uni-Y Tension"),
        2: ((2, 2), "Uni-Z Tension"),
        3: ((0, 0), "Uni-X Compression"),
        4: ((1, 1), "Uni-Y Compression"),
        5: ((2, 2), "Uni-Z Compression"),
        6: ((0, 1), "Shear-XY"),
        7: ((1, 2), "Shear-YZ"),
        8: ((2, 0), "Shear-ZX"),
        9: ((1, 0), "Shear-YX"),
        10: ((2, 1), "Shear-ZY"),
        11: ((0, 2), "Shear-XZ"),
        12: ((0, 0), "Biaxial Tension-XY"),
        13: ((1, 1), "Biaxial Tension-YZ"),
        14: ((2, 2), "Biaxial Tension-ZX"),
        15: ((0, 0), "Volumetric Compression"),
        16: ((0, 0), "Volumetric Expansion"),
    }
    
    if modes is None:
        # Default 6 standard modes
        modes = [0, 1, 2, 6, 11, 7] # Uni-X, Y, Z, Shear-XY, XZ, YZ
    
    loads = []
    for m in modes:
        if m in MODE_INFO:
            loads.append((m, MODE_INFO[m][0], MODE_INFO[m][1]))
        else:
            loads.append((m, (0, 0), f"Mode {m}")) # Fallback
            
    n_plots = len(loads)
    if n_plots == 0: return
    
    n_cols = min(3, n_plots)
    n_rows = int(np.ceil(n_plots / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False)
    vf = data['vf'].flatten()
    
    # Filter by VF range if provided
    if vf_range is not None:
        global_vf_mask = (vf >= vf_range[0]) & (vf <= vf_range[1])
    else:
        global_vf_mask = np.ones_like(vf, dtype=bool)
        
    cmap = plt.get_cmap('viridis')
    # Use full range for colorbar consistency unless range is very narrow
    c_min, c_max = vf.min(), vf.max()
    if vf_range:
        c_min, c_max = max(c_min, vf_range[0]), min(c_max, vf_range[1])
    
    norm = plt.Normalize(vmin=c_min, vmax=c_max)
    
    for i, (m_id, (idx1, idx2), title) in enumerate(loads):
        row, col = divmod(i, n_cols)
        ax = axes[row][col]
        
        mode_mask = (data['mode'].flatten() == m_id) & global_vf_mask
        if not np.any(mode_mask): 
            ax.text(0.5, 0.5, f"No Data for {title}", ha='center', va='center')
            ax.set_title(title)
            continue
            
        E_m, S_m, vf_m = data['E'][mode_mask], data['Cauchy'][mode_mask], vf[mode_mask]
        unique_vfs = np.unique(np.round(vf_m, 3))
        
        for curr_vf in unique_vfs:
            vf_mask = (np.abs(vf_m - curr_vf) < 1e-3)
            if np.sum(vf_mask) < 2: continue
            
            x, y = E_m[vf_mask, idx1, idx2], S_m[vf_mask, idx1, idx2]
            s_idx = np.argsort(x)
            ax.plot(x[s_idx], y[s_idx], color=cmap(norm(curr_vf)), alpha=0.7)
        
        ax.set_title(title); ax.set_xlabel("Strain"); ax.set_ylabel("Stress [MPa]")
        
    # Remove unused subplots
    for i in range(n_plots, n_rows * n_cols):
        row, col = divmod(i, n_cols)
        fig.delaxes(axes[row][col])
    
    plt.tight_layout()
    # Add a single colorbar if multiple plots
    if n_plots > 1:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6, location='right', pad=0.03)
        cbar.set_label(r"Volume Fraction $\rho$")
    _save_and_show(plot_dir, filename, save)

def _plot_comprehensive_stress_strain_interactive(data, plot_dir, save, filename):
    loads = [
        (0, (0,0), "Uni-X"), (1, (1,1), "Uni-Y"), (2, (2,2), "Uni-Z"),
        (6, (0,1), "Shear-XY"), (7, (0,2), "Shear-XZ"), (8, (1,2), "Shear-YZ")
    ]
    vf = data['vf'].flatten()
    fig = make_subplots(rows=2, cols=3, subplot_titles=[l[2] for l in loads])
    
    for i, (m_id, (idx1, idx2), title) in enumerate(loads):
        row, col = i//3 + 1, i%3 + 1
        mask = (data['mode'].flatten() == m_id)
        if not np.any(mask): continue
        
        E_m, S_m, vf_m = data['E'][mask], data['Cauchy'][mask], vf[mask]
        # To keep it interactive but not too heavy, we plot a subset or use Scattergl
        df_m = pd.DataFrame({'E': E_m[:, idx1, idx2], 'S': S_m[:, idx1, idx2], 'VF': vf_m})
        fig.add_trace(go.Scattergl(x=df_m['E'], y=df_m['S'], mode='markers', 
                                   marker=dict(color=df_m['VF'], size=3, colorscale='Viridis'), name=title), row=row, col=col)
    
    fig.update_layout(title="Interactive Stress-Strain Grid", template="plotly_white", height=800)
    _save_and_show(plot_dir, filename, save, is_plotly=True, fig=fig)


# --- Surrogate Evaluation Utilities ---

def plot_surrogate_parity(y_true: Dict[str, np.ndarray], y_pred: Dict[str, np.ndarray], 
                          plot_dir: str, mode: str = 'publication', save: bool = True, filename: str = "parity_plots"):
    """
    Creates parity plots (Predicted vs Actual) for Energy and Stress.
    """
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_surrogate_parity_interactive(y_true, y_pred, plot_dir, save, f"{filename}.html")
    else:
        _plot_surrogate_parity_static(y_true, y_pred, plot_dir, save, f"{filename}.png")

def _plot_surrogate_parity_static(y_true, y_pred, plot_dir, save, filename):
    setup_publication_style()
    psi_true, psi_pred = y_true['Psi'].flatten(), y_pred['Psi'].flatten()
    s_true = np.linalg.norm(y_true['Cauchy'], axis=(1, 2))
    s_pred = np.linalg.norm(y_pred['Cauchy'], axis=(1, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Energy Parity
    axes[0].scatter(psi_true, psi_pred, alpha=0.5, s=10, c=psi_true, cmap='viridis')
    lims = [np.min([axes[0].get_xlim(), axes[0].get_ylim()]), 
            np.max([axes[0].get_xlim(), axes[0].get_ylim()])]
    axes[0].plot(lims, lims, 'k--', alpha=0.75, zorder=0)
    # Calculate Metrics (Energy)
    mse_psi = np.mean((psi_true - psi_pred)**2)
    r2_psi = 1 - (np.sum((psi_true - psi_pred)**2) / np.sum((psi_true - np.mean(psi_true))**2))
    
    axes[0].set_xlabel("True Energy [MPa]"); axes[0].set_ylabel("Pred Energy [MPa]")
    axes[0].set_title(f"Energy Parity\nMSE: {mse_psi:.2e}, $R^2$: {r2_psi:.4f}")
    
    # Stress Parity
    axes[1].scatter(s_true, s_pred, alpha=0.5, s=10, color=HYTOM_COLORS[1])
    lims = [np.min([axes[1].get_xlim(), axes[1].get_ylim()]), 
            np.max([axes[1].get_xlim(), axes[1].get_ylim()])]
    axes[1].plot(lims, lims, 'k--', alpha=0.75, zorder=0)
    # Calculate Metrics (Stress)
    mse_s = np.mean((s_true - s_pred)**2)
    r2_s = 1 - (np.sum((s_true - s_pred)**2) / np.sum((s_true - np.mean(s_true))**2))
    
    axes[1].set_xlabel("True Stress Norm [MPa]"); axes[1].set_ylabel("Pred Stress Norm [MPa]")
    axes[1].set_title(f"Stress Parity\nMSE: {mse_s:.2e}, $R^2$: {r2_s:.4f}")

    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

def _plot_surrogate_parity_interactive(y_true, y_pred, plot_dir, save, filename):
    psi_true, psi_pred = y_true['Psi'].flatten(), y_pred['Psi'].flatten()
    s_true = np.linalg.norm(y_true['Cauchy'], axis=(1, 2))
    s_pred = np.linalg.norm(y_pred['Cauchy'], axis=(1, 2))

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Energy Parity", "Stress Parity"))
    fig.add_trace(go.Scatter(x=psi_true, y=psi_pred, mode='markers', marker=dict(color=psi_true, size=4), name="Energy"), row=1, col=1)
    fig.add_trace(go.Scatter(x=s_true, y=s_pred, mode='markers', marker=dict(color=s_true, size=4), name="Stress"), row=1, col=2)
    
    # Add identity lines
    fig.add_shape(type="line", x0=psi_true.min(), y0=psi_true.min(), x1=psi_true.max(), y1=psi_true.max(), line=dict(color="black", dash="dash"), row=1, col=1)
    fig.add_shape(type="line", x0=s_true.min(), y0=s_true.min(), x1=s_true.max(), y1=s_true.max(), line=dict(color="black", dash="dash"), row=1, col=2)
    
    fig.update_layout(title="Surrogate Model Parity", template="plotly_white")
    _save_and_show(plot_dir, filename, save, is_plotly=True, fig=fig)

def plot_error_distribution(y_true: Dict[str, np.ndarray], y_pred: Dict[str, np.ndarray], 
                           plot_dir: str, save: bool = True, filename: str = "error_dist.png"):
    """Plots relative error distributions for Energy and Stress."""
    setup_publication_style()
    eps = 1e-6
    rel_err_psi = np.abs(y_true['Psi'] - y_pred['Psi']) / (np.abs(y_true['Psi']) + eps) * 100
    
    s_true = np.linalg.norm(y_true['Cauchy'], axis=(1, 2))
    s_pred = np.linalg.norm(y_pred['Cauchy'], axis=(1, 2))
    rel_err_s = np.abs(s_true - s_pred) / (s_true + eps) * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(rel_err_psi.flatten(), bins=50, color=HYTOM_COLORS[2], alpha=0.7, edgecolor='black', range=[0, 5])
    axes[0].set_xlabel("Relative Error Energy [%]"); axes[0].set_title("Energy Error Dist")
    
    axes[1].hist(rel_err_s.flatten(), bins=50, color=HYTOM_COLORS[3], alpha=0.7, edgecolor='black', range=[0, 5])
    axes[1].set_xlabel("Relative Error Stress [%]"); axes[1].set_title("Stress Error Dist")
    
    plt.tight_layout()
    _save_and_show(plot_dir, filename, save)

# --- Neural Network / Training Utilities ---

def plot_training_history(history: Dict[str, list], save_path: Optional[str] = None, mode: str = 'publication', title: str = "Training History"):
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_history_interactive(history, save_path, title)
    else:
        _plot_history_static(history, save_path, title)

def _plot_history_static(history, save_path, title):
    setup_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # Handle X-axis scaling for reconstructed history (e.g. 50 points for 5000 epochs)
    if len(history['train_loss']) <= 100 and len(history['train_loss']) > 0:
        multiplier = 5000 // len(history['train_loss'])
        epochs = np.arange(1, len(history['train_loss']) + 1) * multiplier
    else:
        epochs = np.arange(1, len(history['train_loss']) + 1)
    
    # --- Total Loss ---
    ax1.semilogy(epochs, history['train_loss'], label='Train Total', linewidth=2, color=HYTOM_COLORS[0])
    ax1.semilogy(epochs, history['val_loss'], '--', label='Val Total', linewidth=2, color=HYTOM_COLORS[1])
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Training vs Validation Loss')
    ax1.legend(loc='best', frameon=True, fontsize=10)
    ax1.grid(False)
    ax1.set_facecolor('white')
    
    # --- Physics Components ---
    ax2.semilogy(epochs, history['loss_psi'], label=r'Energy $\Psi$ (Train)', color=HYTOM_COLORS[2], alpha=0.9)
    ax2.semilogy(epochs, history['loss_s'], label=r'Stress $\sigma$ (Train)', color=HYTOM_COLORS[3], alpha=0.9)
    
    if 'val_loss_psi' in history and len(history['val_loss_psi']) > 0:
        ax2.semilogy(epochs, history['val_loss_psi'], '--', label=r'Energy $\Psi$ (Val)', color=HYTOM_COLORS[2], alpha=0.6)
    if 'val_loss_s' in history and len(history['val_loss_s']) > 0:
        ax2.semilogy(epochs, history['val_loss_s'], '--', label=r'Stress $\sigma$ (Val)', color=HYTOM_COLORS[3], alpha=0.6)
        
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss'); ax2.set_title('Physics Component Convergence')
    ax2.legend(loc='best', frameon=True, fontsize=10, ncol=2)
    ax2.grid(False)
    ax2.set_facecolor('white')
    
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path if not os.path.isdir(save_path) else os.path.join(save_path, "history.png"), 
                    dpi=300, bbox_inches='tight', facecolor='white')
    if plt.get_backend().casefold() != 'agg': plt.show()
    plt.close()

def _plot_history_interactive(history, save_path, title):
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Total Loss", "Physics Components"))
    fig.add_trace(go.Scatter(x=epochs, y=history['train_loss'], name='Train'), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history['val_loss'], name='Val', line=dict(dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history['loss_psi'], name='Energy (Train)', line=dict(color=HYTOM_COLORS[0])), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=history['loss_s'], name='Stress (Train)', line=dict(color=HYTOM_COLORS[1])), row=1, col=2)
    
    if 'val_loss_psi' in history and len(history['val_loss_psi']) > 0:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_loss_psi'], name='Energy (Val)', line=dict(color=HYTOM_COLORS[0], dash='dash')), row=1, col=2)
    if 'val_loss_s' in history and len(history['val_loss_s']) > 0:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_loss_s'], name='Stress (Val)', line=dict(color=HYTOM_COLORS[1], dash='dash')), row=1, col=2)
        
    fig.update_yaxes(type="log"); fig.update_layout(title_text=title, template='plotly_white')
    if save_path:
        p = save_path if not os.path.isdir(save_path) else os.path.join(save_path, "history.html")
        fig.write_html(p)
    fig.show()

def plot_hpo_analysis(study, save_path: Optional[str] = None, mode: str = 'publication'):
    if not HAS_OPTUNA_VIS: return
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_hpo_interactive(study, save_path)
    else:
        _plot_hpo_static(study, save_path)

def _plot_hpo_static(study, save_path):
    setup_publication_style()
    
    # 1. Optimization History
    ax = opt_vis_plt.plot_optimization_history(study)
    
    # --- Refine Aesthetics ---
    ax.grid(False)
    ax.set_facecolor('white')
    ax.figure.set_facecolor('white')
    
    # Show all axis spines (standard box)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.2)
    
    # Remove scientific notation (e10)
    import matplotlib.ticker as ticker
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.yaxis.get_major_formatter().set_scientific(False)
    ax.ticklabel_format(style='plain', axis='y')
    
    # Use log scale for the Y axis to better visualize convergence across orders of magnitude
    ax.set_yscale('log')
    
    # Filter extreme outliers from the visual range and focus on competitive trials
    trial_values = [t.value for t in study.trials if t.value is not None and t.value < 1e6]
    if trial_values:
        v_min, v_max = min(trial_values), max(trial_values)
        # Ensure we don't have non-positive values for log scale
        v_min = max(v_min, 1e-12)
        ax.set_ylim(bottom=v_min * 0.5, top=v_max * 2.0)
    
    # Enhance visibility of trial points
    for child in ax.get_children():
        from matplotlib.collections import PathCollection
        if isinstance(child, PathCollection):
            child.set_alpha(0.8) # Make points more visible
            child.set_sizes([30]) # Increase point size
    
    # Keep legend inside
    if ax.get_legend():
        ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.8)
    
    if save_path:
        p1 = save_path if not os.path.isdir(save_path) else os.path.join(save_path, "hpo_history.png")
        plt.savefig(p1, dpi=300, bbox_inches='tight', facecolor='white')
    if plt.get_backend().casefold() != 'agg': plt.show()
    plt.close()

    # 2. Parameter Importances
    try: 
        import optuna.importance
        
        # Extract importance data
        importances = optuna.importance.get_param_importances(study)
        
        # Human-readable mapping
        name_map = {
            'lr': 'Learning Rate',
            'batch_size': 'Batch Size',
            'n_layers': 'Hidden Layers',
            'n_units': 'Units per Layer'
        }
        params = [name_map.get(k, k) for k in importances.keys()]
        values = list(importances.values())
        
        # Manually create vertical bar chart for better style control
        fig, ax = plt.subplots(figsize=(12, 7)) # Expanded size
        ax.bar(params, values, color=HYTOM_COLORS[0], alpha=0.8, edgecolor='black', linewidth=1.2)
        
        # Aesthetics
        ax.set_facecolor('white')
        fig.set_facecolor('white')
        ax.set_title("Hyperparameter Importances")
        ax.set_ylabel("Importance Score")
        ax.set_xlabel("Parameters")
        ax.grid(False)
        
        # Show black axis lines (spines)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(1.2)
            
        plt.xticks(rotation=45, ha='right')
        
        if save_path:
            p2 = save_path if not os.path.isdir(save_path) else os.path.join(save_path, "hpo_importances.png")
            plt.savefig(p2, dpi=300, bbox_inches='tight', facecolor='white')
        
        if plt.get_backend().casefold() != 'agg': plt.show()
        plt.close()
        
    except Exception as e: 
        logger.warning(f"Could not plot parameter importances: {e}")

def _plot_hpo_interactive(study, save_path):
    # 1. Optimization History
    fig1 = opt_vis.plot_optimization_history(study)
    fig1.update_layout(template="plotly_white")
    if save_path:
        p1 = save_path if not os.path.isdir(save_path) else os.path.join(save_path, "hpo_history.html")
        fig1.write_html(p1)
    fig1.show()
    
    # 2. Parameter Importances
    try:
        fig2 = opt_vis.plot_param_importances(study)
        fig2.update_layout(template="plotly_white")
        if save_path:
            p2 = save_path if not os.path.isdir(save_path) else os.path.join(save_path, "hpo_importances.html")
            fig2.write_html(p2)
        fig2.show()
    except Exception as e:
        logger.warning(f"Could not plot interactive parameter importances: {e}")

# --- Optimization Utilities ---

def plot_optimization_history(obj_history: List[float], save_path: str, mode: str = 'publication', title: str = "Optimization History"):
    if mode == 'interactive' and HAS_PLOTLY:
        _plot_optimization_history_interactive(obj_history, save_path, title)
    else:
        _plot_optimization_history_static(obj_history, save_path, title)

def _plot_optimization_history_static(obj_history, save_path, title):
    setup_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    iters = np.arange(1, len(obj_history) + 1)
    ax.plot(iters, obj_history, marker='o', markersize=4, markevery=max(1, len(obj_history)//20))
    ax.set_xlabel('Global Iteration'); ax.set_ylabel('Objective (PE)'); ax.set_title(title)
    if len(obj_history) > 0 and (max(obj_history) / (min(obj_history) + 1e-12)) > 100: ax.set_yscale('log')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight'); plt.close()

def _plot_optimization_history_interactive(obj_history, save_path, title):
    iters = np.arange(1, len(obj_history) + 1)
    fig = go.Figure(data=go.Scatter(x=iters, y=obj_history, mode='lines+markers', name='Objective'))
    fig.update_layout(title=title, xaxis_title="Iteration", yaxis_title="Objective", template="plotly_white")
    if save_path:
        fig.write_html(save_path.replace('.png', '.html'))
    fig.show()

# --- Macroscale & Advanced Optimization Utilities ---

def plot_optimization_summary(obj_history: List[float], vol_history: List[float], 
                              target_vol: float, plot_dir: str, save: bool = True, filename: str = "opt_summary.png"):
    """
    Dual-axis plot for Objective and Volume constraint fulfillment.
    """
    setup_publication_style()
    iters = np.arange(1, len(obj_history) + 1)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color1 = HYTOM_COLORS[0]
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Objective (Compliance)", color=color1)
    ax1.plot(iters, obj_history, color=color1, marker='o', markersize=3, label="Objective")
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()
    color2 = HYTOM_COLORS[1]
    ax2.set_ylabel("Volume Fraction", color=color2)
    ax2.plot(iters, vol_history, color=color2, linestyle='--', label="Volume")
    ax2.axhline(y=target_vol, color='red', linestyle=':', alpha=0.6, label="Target")
    ax2.tick_params(axis='y', labelcolor=color2)
    
    plt.title("Optimization Summary")
    fig.tight_layout()
    _save_and_show(plot_dir, filename, save)

# --- Microscale Benchmark Utilities ---

def plot_micro_stress_strain(data: Dict[str, np.ndarray], mode_name: str, 
                             plot_dir: Optional[str] = None, save: bool = True, filename: Optional[str] = None):
    """
    Plots Stress vs Strain curves for all Volume Fractions in a Dataset.
    Designed to work with the output from DataProcessor.get_mode_data().
    """
    setup_publication_style()
    
    e11 = data['strain']
    s11 = data['stress']
    vfs = data['vf']
    
    if len(e11) == 0:
        logger.warning(f"No data to plot for mode {mode_name}")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(vmin=vfs.min(), vmax=max(1.0, vfs.max()))
    
    unique_vfs = np.unique(vfs)
    for vf in unique_vfs:
        mask = (vfs == vf)
        # Sort by strain for a clean curve
        sort_idx = np.argsort(np.abs(e11[mask]))
        ax.plot(e11[mask][sort_idx], s11[mask][sort_idx], color=cmap(norm(vf)), alpha=0.9, linewidth=2.0)

    ax.set_xlabel(r"Strain $E_{ij}$")
    ax.set_ylabel(r"Stress $\sigma_{ij}$ [MPa]")
    ax.set_title(f"Stress-Strain Response ({mode_name})", pad=20)
    
    # Colorbar for Volume Fraction
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(r"Volume Fraction $\rho$")
    
    plt.tight_layout()
    
    fname = filename if filename else f"stress_strain_{mode_name}.pdf"
    _save_and_show(plot_dir, fname, save)

def plot_micro_master_stiffness(master_data: List[Dict], mode_name: str, Es_ref: float = 1.245,
                                plot_dir: Optional[str] = None, save: bool = True, filename: Optional[str] = None):
    """
    Generates a Master Stiffness Benchmark Plot (Relative Modulus vs. Volume Fraction).
    
    Args:
        master_data: List of dicts with 'vf', 'E_star', and 'mesh_type' (lattice family).
        mode_name: Name of the loading mode for the title.
        Es_ref: Reference material modulus for normalization.
    """
    if not master_data:
        logger.warning("No master data to plot.")
        return

    import pandas as pd
    df = pd.DataFrame(master_data)
    
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'x']
    
    # Group by lattice family (mesh_type)
    for i, (name, group) in enumerate(df.groupby('mesh_type')):
        group = group.sort_values('vf')
        relative_E = group['E_star'] / Es_ref
        
        ax.plot(group['vf'], relative_E, marker=markers[i % len(markers)], 
                 color=HYTOM_COLORS[i % len(HYTOM_COLORS)], markersize=8, 
                 label=str(name).upper(), linewidth=2, alpha=0.9, 
                 markeredgecolor='white', markeredgewidth=0.5)

    # Theoretical Bounds
    vf_range = np.linspace(0.01, 1.0, 100)
    ax.plot(vf_range, vf_range, 'k--', alpha=0.4, label=r"Linear Bound ($E^* \propto \rho$)")
    ax.plot(vf_range, vf_range**2, 'k:', alpha=0.3, label=r"Bending Bound ($E^* \propto \rho^2$)")

    ax.set_title(f"Stiffness Benchmark ({mode_name})", fontsize=16, pad=25)
    ax.set_xlabel(r"Volume Fraction $\rho$")
    ax.set_ylabel(r"Relative Stiffness $E^* / E_s$")
    
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.1)
    
    ax.legend(frameon=True, shadow=True, facecolor='white', framealpha=1.0, loc='upper left')
    plt.tight_layout()
    
    fname = filename if filename else f"master_stiffness_{mode_name}.pdf"
    _save_and_show(plot_dir, fname, save)
