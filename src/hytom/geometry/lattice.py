
import numpy as np
import itertools

from typing import List, Tuple

def get_lattice_struts(lattice_type: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns the strut connectivity for the specified lattice type.

    Args:
        lattice_type: Type of lattice, e.g., 'diamond', 'bcc', 'fcc', etc.
    
    Returns:
        List of pairs of points representing struts.
    """
    struts = []
    def add(p1, p2): struts.append((np.array(p1), np.array(p2)))

    if lattice_type.lower() == 'simple_cubic':
        add([0,0,0], [1,0,0]); add([0,0,0], [0,1,0]); add([0,0,0], [0,0,1])
        add([1,1,1], [0,1,1]); add([1,1,1], [1,0,1]); add([1,1,1], [1,1,0])
        add([1,0,0], [1,1,0]); add([1,0,0], [1,0,1])
        add([0,1,0], [1,1,0]); add([0,1,0], [0,1,1])
        add([0,0,1], [1,0,1]); add([0,0,1], [0,1,1])

    elif lattice_type.lower() == 'bcc':
        center = np.array([0.5, 0.5, 0.5])
        corners = [[0,0,0], [1,0,0], [0,1,0], [1,1,0],
                   [0,0,1], [1,0,1], [0,1,1], [1,1,1]]
        for c in corners:
            add(c, center)

    elif lattice_type.lower() == 'fcc':
        face_centers = [
            [0.5, 0.5, 0.0], [0.5, 0.5, 1.0], 
            [0.5, 0.0, 0.5], [0.5, 1.0, 0.5], 
            [0.0, 0.5, 0.5], [1.0, 0.5, 0.5] 
        ]
        corners = [[0,0,0], [1,0,0], [0,1,0], [1,1,0],
                   [0,0,1], [1,0,1], [0,1,1], [1,1,1]]
        for fc in face_centers:
            for c in corners:
                if np.linalg.norm(np.array(fc)-np.array(c)) < 0.71:
                    add(c, fc)
    elif lattice_type.lower() == 'octet':
        nodes = []
        for x in [0,1]: 
            for y in [0,1]: 
                for z in [0,1]: nodes.append(np.array([x,y,z]))
        nodes.extend([
            [0.5, 0.5, 0.0], [0.5, 0.5, 1.0], 
            [0.5, 0.0, 0.5], [0.5, 1.0, 0.5], 
            [0.0, 0.5, 0.5], [1.0, 0.5, 0.5]
        ])
        nodes = np.unique(np.array(nodes), axis=0)
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                dist = np.linalg.norm(nodes[i] - nodes[j])
                if np.isclose(dist, 0.70710678, atol=1e-4):
                    add(nodes[i], nodes[j])

    elif lattice_type.lower() == 'diamond':
        internal_sites = [
            [0.25, 0.25, 0.25], [0.75, 0.75, 0.25],
            [0.75, 0.25, 0.75], [0.25, 0.75, 0.75]
        ]
        fcc_nodes = []
        for x in [0,0.5,1]:
            for y in [0,0.5,1]:
                for z in [0,0.5,1]:
                    if (x%1 + y%1 + z%1) % 1.0 == 0:
                            fcc_nodes.append([x,y,z])
        for site in internal_sites:
            site_arr = np.array(site)
            for neighbor in fcc_nodes:
                dist = np.linalg.norm(site_arr - np.array(neighbor))
                if dist < 0.44: 
                    add(site, neighbor)

    elif lattice_type.lower() == 'fluorite':
        dx = [0.25, 0.75]; dy = [0.25, 0.75]; dz = [0.25, 0.75]
        fcc_nodes = [] 
        for x in [0, 0.5, 1]:
            for y in [0, 0.5, 1]:
                for z in [0, 0.5, 1]:
                    is_corner = (x in [0,1]) and (y in [0,1]) and (z in [0,1])
                    is_face = ([x,y,z].count(0.5) == 2)
                    if is_corner or is_face:
                        fcc_nodes.append([x,y,z])
        for x in dx:
            for y in dy:
                for z in dz:
                    site = np.array([x,y,z])
                    for neighbor in fcc_nodes:
                        dist = np.linalg.norm(site - np.array(neighbor))
                        if dist < 0.44:
                            add(site, neighbor)

    elif lattice_type.lower() == 'isotruss':
        # Interpreted as Face Isogrid (Pyramidal reinforcement)
        # Frame
        for i in range(3):
            p1 = [0,0,0]; p1[i]=1; add([0,0,0], p1) # Axes
        # Face X diagonals
        add([0,0,0], [0,1,1]); add([0,1,0], [0,0,1])
        add([1,0,0], [1,1,1]); add([1,1,0], [1,0,1])
        # Face Y diagonals
        add([0,0,0], [1,0,1]); add([0,0,1], [1,0,0])
        add([0,1,0], [1,1,1]); add([0,1,1], [1,1,0])
        # Face Z diagonals
        add([0,0,0], [1,1,0]); add([1,0,0], [0,1,0])
        add([0,0,1], [1,1,1]); add([1,0,1], [0,1,1])

    elif lattice_type.lower() == 're_entrant': 
        # 3D Auxetic Honeycomb (Bow-tie)
        inset = 0.25 # Depth of the re-entrant part
        corners = list(itertools.product([0, 1], repeat=3))
        for corner in corners:
            # Inset point
            p_in = np.array([inset if x == 0 else (1 - inset) for x in corner])
            add(corner, p_in) 
            # Connect inset to neighbors
            x, y, z = p_in
            target_x = 0.75 if x == 0.25 else 0.25
            target_y = 0.75 if y == 0.25 else 0.25
            target_z = 0.75 if z == 0.25 else 0.25
            add(p_in, [target_x, y, z])
            add(p_in, [x, target_y, z])
            add(p_in, [x, y, target_z])
            
    # Note: Voronoi-based lattices (Truncated Octahedron, Weaire-Phelan) 
    # require spatial tessellation not easily represented by simple struts
    # without additional libraries like scipy.spatial.Voronoi.
    # For now, we keep the strut-based definitions.
    
    elif lattice_type.lower() == 'truncated_cube':
        # Truncated Cube: Cut corners off a cube
        # Truncation distance t for regular truncated cube:
        t = 1.0 / (2.0 + np.sqrt(2.0)) # approx 0.293
        
        # Generate vertices for a single corner (0,0,0) and rotate/shift
        def get_corner_verts(cx, cy, cz):
            # Directions from corner into cube
            dirs = []
            for axis in range(3):
                d = np.zeros(3)
                d[axis] = 1.0 if [cx,cy,cz][axis] == 0 else -1.0
                dirs.append(d)
            
            # The 3 vertices replacing this corner
            v1 = np.array([cx,cy,cz]) + dirs[0]*t
            v2 = np.array([cx,cy,cz]) + dirs[1]*t
            v3 = np.array([cx,cy,cz]) + dirs[2]*t
            return v1, v2, v3

        corners = list(itertools.product([0, 1], repeat=3))
        
        # Add triangle edges (at the cut corners)
        for c in corners:
            v1, v2, v3 = get_corner_verts(*c)
            add(v1, v2); add(v2, v3); add(v3, v1)
            
        # Add octagon edges (connecting corners)
        all_verts = []
        for c in corners:
            all_verts.extend(get_corner_verts(*c))
        
        for i in range(len(all_verts)):
            for j in range(i+1, len(all_verts)):
                dist = np.linalg.norm(all_verts[i] - all_verts[j])
                if np.isclose(dist, 1.0 - 2*t, atol=1e-4):
                    add(all_verts[i], all_verts[j])

    elif lattice_type.lower() == 'rhombic_dodecahedron':
        # Dual of Cuboctahedron / Space filling
        corners = list(itertools.product([0, 1], repeat=3))
        face_centers = [
            [0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [0.5, 0.0, 0.5], 
            [0.5, 1.0, 0.5], [0.0, 0.5, 0.5], [1.0, 0.5, 0.5]
        ]
        for c in corners:
            for fc in face_centers:
                if np.isclose(np.linalg.norm(np.array(c) - np.array(fc)), 0.70710678, atol=1e-4):
                    add(c, fc)

    else:
        raise ValueError(f"Unknown lattice type: {lattice_type}")
        
    return struts
