# 1. Geometry and Lattices

The geometry module (`src/hytom/geometry/`) is the foundational engine of HyTOM. It bridges the gap between macroscopic topology optimization and physically realizable 3D architectures, translating density fields into complex microscopic lattice structures.

---

## ⚡ Generation Pipeline

HyTOM utilizes a high-resolution voxel-based pipeline to generate smooth, watertight 3D meshes from underlying structural graphs.

```mermaid
graph TD
    %% Node Definitions
    DEFN["Lattice Definition (Struts)"]
    GRAPH["Graph Assembly & Tiling"]
    MAP["Density-to-Radius Mapping"]
    VOXEL["High-Res Voxelization (SDF)"]
    MC["Marching Cubes Extraction"]
    POST["Laplacian Smoothing"]
    EXPORT["Export: STL / VTU / PLY"]

    %% Flow Connections
    DEFN  --> GRAPH
    GRAPH --> MAP
    MAP   --> VOXEL
    VOXEL --> MC
    MC    --> POST
    POST  --> EXPORT
```

---

## 2. Supported Lattice Architectures

HyTOM features an extensive registry of 3D unit cells, categorized by their structural behavior and symmetry properties.

### 2.1 Structural & Performance Lattices
-   **`Simple Cubic`**: Basic orthogonal struts. High stiffness in axial directions but bending-dominated.
-   **`BCC` (Body-Centered Cubic)**: Efficient space-filling with diagonal struts.
-   **`FCC` (Face-Centered Cubic)**: High connectivity lattice with superior shear resistance.
-   **`Octet`**: A combination of FCC and tetrahedral cells. **Stretch-dominated** and nearly isotropic, providing extreme stiffness-to-weight ratios.

### 2.2 Crystal & Biomimetic Lattices
-   **`Diamond`**: Mimics the atomic structure of carbon diamond. Exhibits exceptional symmetry and smooth force distribution.
-   **`Fluorite`**: Based on the $CaF_2$ crystal system, optimized for multi-directional stability.
-   **`Rhombic Dodecahedron`**: A space-filling polyhedral lattice with high volumetric efficiency.

### 2.3 Functional Metamaterials
-   **`Re-entrant` (Auxetic)**: A specialized geometry that exhibits a **negative Poisson's ratio**. It expands in all directions when stretched, making it ideal for impact absorption.
-   **`IsoTruss`**: High-performance truss structure optimized for torsional rigidity.

---

## 3. Computational Representation

### 3.1 Graph-Based Tiling (`graph.py`)
Lattices are initially represented as nodes and struts within a normalized unit cube $[0, 1]^3$. To fill a macroscopic domain, HyTOM:
1.  Calculates the optimal tiling frequency based on the global **Pitch** (unit cell size).
2.  Performs periodic duplication and spatial shifting.
3.  Utilizes a fast **Disjoint Set Union (DSU)** approach to merge nodes at cell interfaces, ensuring structural continuity.

### 3.2 Physics-Aware Meshing (`mesh.py`)
To ensure the generated mesh accurately reflects the optimizer's intent, the radius ($r$) of every strut is mapped to the local density $\rho$:

$$ r(\rho) = \text{Pitch} \cdot \sqrt{\frac{\rho}{C_{lattice}}} $$

Where $C_{lattice}$ is a geometric constant specific to each lattice type. This ensures that the **Volume Fraction** of the final 3D model exactly matches the predicted density $\rho$.

### 3.3 SDF & Marching Cubes
The 1D graph is "inflated" into a 3D volume using a **Signed Distance Function (SDF)**. This SDF is sampled on a dense voxel grid, and the **Marching Cubes** algorithm is applied to extract a smooth, manifold triangular mesh suitable for both FEA verification and additive manufacturing.
