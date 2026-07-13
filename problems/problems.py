import numpy as np


# --- 1. MESH GENERATION ---

def _create_mesh(nelx, nely, nelz, lx, ly, lz):
    """Generate a structured hexahedral mesh for a beam/rectangular geometry."""
    x = np.linspace(0, lx, nelx+1)
    y = np.linspace(0, ly, nely+1)
    z = np.linspace(0, lz, nelz+1)
    nodes = np.stack(np.meshgrid(x, y, z, indexing='ij'), axis=-1).reshape(-1, 3)
    
    ny, nz = nely+1, nelz+1
    
    i, j, k = np.meshgrid(np.arange(nelx), np.arange(nely), np.arange(nelz), indexing='ij')
    
    n0 = i*ny*nz + j*nz + k
    n1 = (i+1)*ny*nz + j*nz + k
    n2 = (i+1)*ny*nz + (j+1)*nz + k
    n3 = i*ny*nz + (j+1)*nz + k
    n4 = i*ny*nz + j*nz + (k+1)
    n5 = (i+1)*ny*nz + j*nz + (k+1)
    n6 = (i+1)*ny*nz + (j+1)*nz + (k+1)
    n7 = i*ny*nz + (j+1)*nz + (k+1)
    
    conn = np.stack([n0, n1, n2, n3, n4, n5, n6, n7], axis=-1).reshape(-1, 8)
    
    return nodes, conn


# --- 2. BOUNDARY CONDITION HELPERS ---

def _setup_cantilever_bc(nodes, load_magnitude=-1.0, displacement_control=False, load_type="BOTTOM_LINE"):
    fixed_dofs = np.ones(nodes.shape[0] * 3) # 1.0 = Free, 0.0 = Fixed
    prescribed_values = np.zeros(nodes.shape[0] * 3)
    
    min_x, max_x = np.min(nodes[:,0]), np.max(nodes[:,0])
    min_y, max_y = np.min(nodes[:,1]), np.max(nodes[:,1])
    min_z, max_z = np.min(nodes[:,2]), np.max(nodes[:,2])
    
    tol = 1e-4
    fixed_mask = nodes[:, 0] < min_x + tol
    fixed_dofs[np.repeat(fixed_mask, 3)] = 0.0
    
    if load_type == "BOTTOM_LINE":
        load_mask = (nodes[:, 0] > max_x - tol) & (nodes[:, 1] < min_y + tol)
    elif load_type == "CENTER_POINT":
        mid_y, mid_z = (min_y + max_y)/2, (min_z + max_z)/2
        dists = (nodes[:, 0] - max_x)**2 + (nodes[:, 1] - mid_y)**2 + (nodes[:, 2] - mid_z)**2
        load_mask = np.zeros(nodes.shape[0], dtype=bool)
        load_mask[np.argmin(dists)] = True
    else:
        load_mask = nodes[:,0] > max_x - tol

    if displacement_control:
        fixed_dofs[np.where(load_mask)[0] * 3 + 1] = 0.0 # Standard cantilever load in Y
        prescribed_values[np.where(load_mask)[0] * 3 + 1] = load_magnitude
    else:
        n_load_nodes = np.sum(load_mask)
        prescribed_values[np.where(load_mask)[0] * 3 + 1] = load_magnitude / max(1, n_load_nodes)
        
    return fixed_dofs, prescribed_values

def _setup_mbb_beam_bc(nodes, load_magnitude=-1.0, displacement_control=False):
    fixed_dofs = np.ones(nodes.shape[0] * 3)
    prescribed_values = np.zeros(nodes.shape[0] * 3)
    
    xmin, xmax = np.min(nodes[:,0]), np.max(nodes[:,0])
    ymin, ymax = np.min(nodes[:,1]), np.max(nodes[:,1])
    zmin, zmax = np.min(nodes[:,2]), np.max(nodes[:,2])
    tol = 1e-4
    
    # Support at bottom corners/lines
    left_bot_mask = (nodes[:, 0] < xmin + tol) & (nodes[:, 1] < ymin + tol)
    right_bot_mask = (nodes[:, 0] > xmax - tol) & (nodes[:, 1] < ymin + tol)
    
    # Fix vertical displacement at supports
    fixed_dofs[np.where(left_bot_mask | right_bot_mask)[0]*3 + 1] = 0.0
    
    # Fix horizontal displacement at left support to prevent rigid body motion in X
    fixed_dofs[np.where(left_bot_mask)[0]*3 + 0] = 0.0

    # Fix Z displacement at all support nodes to prevent rigid body mode in Z
    fixed_dofs[np.where(left_bot_mask | right_bot_mask)[0]*3 + 2] = 0.0
    
    # Load at top-center
    mid_x = (xmin + xmax) / 2.0
    load_mask = (np.abs(nodes[:, 0] - mid_x) < tol) & (nodes[:, 1] > ymax - tol)
    
    if displacement_control:
        fixed_dofs[np.where(load_mask)[0]*3 + 1] = 0.0
        prescribed_values[np.where(load_mask)[0]*3 + 1] = load_magnitude
    else:
        n_nodes = np.sum(load_mask)
        prescribed_values[np.where(load_mask)[0]*3 + 1] = load_magnitude / max(1, n_nodes)
        
    return fixed_dofs, prescribed_values

def _setup_l_bracket_bc(nodes, load_magnitude=-1.0, displacement_control=False):
    fixed_dofs = np.ones(nodes.shape[0] * 3)
    prescribed_values = np.zeros(nodes.shape[0] * 3)
    
    xmin, xmax = np.min(nodes[:, 0]), np.max(nodes[:, 0])
    ymin, ymax = np.min(nodes[:, 1]), np.max(nodes[:, 1])
    tol = 1e-4
    
    top_mask = nodes[:, 1] > ymax - tol
    fixed_dofs[np.repeat(top_mask, 3)] = 0.0
    
    load_mask = (nodes[:, 0] > xmax - tol)
    
    if displacement_control:
        fixed_dofs[np.where(load_mask)[0]*3 + 1] = 0.0
        prescribed_values[np.where(load_mask)[0]*3 + 1] = load_magnitude
    else:
        n_nodes = np.count_nonzero(load_mask)
        prescribed_values[np.where(load_mask)[0]*3 + 1] = load_magnitude / max(1, n_nodes)
        
    return fixed_dofs, prescribed_values

def _setup_combined_bc(nodes, angle_rad=0.0, disp_x=0.0, disp_y=0.0, fix_root=True):
    fixed_dofs = np.ones(nodes.shape[0] * 3)
    prescribed_values = np.zeros(nodes.shape[0] * 3)
    
    min_x, max_x = np.min(nodes[:, 0]), np.max(nodes[:, 0])
    min_y, max_y = np.min(nodes[:, 1]), np.max(nodes[:, 1])
    min_z, max_z = np.min(nodes[:, 2]), np.max(nodes[:, 2])
    
    cy, cz = (min_y + max_y) / 2.0, (min_z + max_z) / 2.0
    tol = 1e-4
    if fix_root:
        root_mask = nodes[:, 0] < min_x + tol
        fixed_dofs[np.repeat(root_mask, 3)] = 0.0

    tip_mask = nodes[:, 0] > max_x - tol
    tip_indices = np.where(tip_mask)[0]
    
    if len(tip_indices) > 0:
        dy, dz = nodes[tip_indices, 1] - cy, nodes[tip_indices, 2] - cz
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        uy_rot, uz_rot = dy * (c - 1) - dz * s, dy * s + dz * (c - 1)
        
        fixed_dofs[tip_indices * 3 + 0] = 0.0
        prescribed_values[tip_indices * 3 + 0] = disp_x
        fixed_dofs[tip_indices * 3 + 1] = 0.0
        prescribed_values[tip_indices * 3 + 1] = uy_rot + disp_y
        fixed_dofs[tip_indices * 3 + 2] = 0.0
        prescribed_values[tip_indices * 3 + 2] = uz_rot
    return fixed_dofs, prescribed_values


# --- 3. HIGH-LEVEL APIS ---

def get_cantilever_bottom_line(prob_cfg, displacement_control=None):
    if displacement_control is None:
        displacement_control = (prob_cfg.bc_type == "DISPLACEMENT")
    load_val = prob_cfg.load_disp if displacement_control else prob_cfg.load_mag
    
    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    fixed_dofs, f_ext = _setup_cantilever_bc(nodes, load_val, displacement_control, "BOTTOM_LINE")
    def load_func(factor):
        _, vals = _setup_cantilever_bc(nodes, load_val * factor, displacement_control, "BOTTOM_LINE")
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

def get_mbb_beam(prob_cfg, displacement_control=None):
    if displacement_control is None:
        displacement_control = (prob_cfg.bc_type == "DISPLACEMENT")
    load_val = prob_cfg.load_disp if displacement_control else prob_cfg.load_mag

    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    fixed_dofs, f_ext = _setup_mbb_beam_bc(nodes, load_val, displacement_control)
    def load_func(factor):
        _, vals = _setup_mbb_beam_bc(nodes, load_val * factor, displacement_control)
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

def get_l_bracket(prob_cfg, displacement_control=None):
    if displacement_control is None:
        displacement_control = (prob_cfg.bc_type == "DISPLACEMENT")
    load_val = prob_cfg.load_disp if displacement_control else prob_cfg.load_mag

    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    fixed_dofs, f_ext = _setup_l_bracket_bc(nodes, load_val, displacement_control)
    def load_func(factor):
        _, vals = _setup_l_bracket_bc(nodes, load_val * factor, displacement_control)
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

def get_bending_elongation(prob_cfg, displacement_control=True):
    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    # Combined Axial + Bending displacement control
    fixed_dofs, f_ext = _setup_combined_bc(nodes, angle_rad=0.0, disp_x=prob_cfg.load_disp, disp_y=prob_cfg.bending_y)
    def load_func(factor):
        _, vals = _setup_combined_bc(nodes, angle_rad=0.0, disp_x=prob_cfg.load_disp * factor, disp_y=prob_cfg.bending_y * factor)
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

def get_twisting_elongation(prob_cfg, displacement_control=True):
    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    # Combined Axial + Twisting displacement control
    fixed_dofs, f_ext = _setup_combined_bc(nodes, angle_rad=prob_cfg.twist_rad, disp_x=prob_cfg.load_disp, disp_y=0.0)
    def load_func(factor):
        _, vals = _setup_combined_bc(nodes, angle_rad=prob_cfg.twist_rad * factor, disp_x=prob_cfg.load_disp * factor, disp_y=0.0)
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

def get_bending_twisting(prob_cfg, displacement_control=True):
    nodes, conn = _create_mesh(prob_cfg.nx, prob_cfg.ny, prob_cfg.nz, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz)
    # Combined Bending + Twisting displacement control
    fixed_dofs, f_ext = _setup_combined_bc(nodes, angle_rad=prob_cfg.twist_rad, disp_x=0.0, disp_y=prob_cfg.bending_y)
    def load_func(factor):
        _, vals = _setup_combined_bc(nodes, angle_rad=prob_cfg.twist_rad * factor, disp_x=0.0, disp_y=prob_cfg.bending_y * factor)
        return vals
    return nodes, conn, fixed_dofs, f_ext, load_func

ProblemRegistry = {
    "CANTILEVER_BOTTOM_LINE": get_cantilever_bottom_line,
    "MBB_BEAM": get_mbb_beam,
    "L_BRACKET": get_l_bracket,
    "BENDING_ELONGATION": get_bending_elongation,
    "TWISTING_ELONGATION": get_twisting_elongation,
    "BENDING_TWISTING": get_bending_twisting
}

def get_problem_setup(name, prob_cfg, displacement_control=None):
    if name not in ProblemRegistry:
        raise ValueError(f"Problem '{name}' not found. Available: {list(ProblemRegistry.keys())}")
    return ProblemRegistry[name](prob_cfg, displacement_control=displacement_control)
