import pytest
import numpy as np
from hytom.geometry.lattice import get_lattice_struts
from hytom.geometry.mesh import LatticeMesher

LATTICE_TYPES = [
    'simple_cubic', 'bcc', 'fcc', 'octet', 'diamond', 
    'fluorite', 'isotruss', 're_entrant', 'truncated_cube', 
    'rhombic_dodecahedron'
]

@pytest.mark.parametrize("l_type", LATTICE_TYPES)
def test_lattice_generation_struts(l_type):
    """Verify that each lattice type generates a non-empty set of valid struts."""
    struts = get_lattice_struts(l_type)
    assert len(struts) > 0
    
    for p1, p2 in struts:
        assert p1.shape == (3,)
        assert p2.shape == (3,)
        # Points should be within the unit cell [0, 1]^3
        assert np.all(p1 >= -1e-6) and np.all(p1 <= 1.0 + 1e-6)
        assert np.all(p2 >= -1e-6) and np.all(p2 <= 1.0 + 1e-6)
        # Strut should have non-zero length
        assert np.linalg.norm(p1 - p2) > 1e-6

@pytest.mark.parametrize("l_type", LATTICE_TYPES)
def test_voxel_meshing_exhaustive(l_type):
    """Verify that the LatticeMesher can handle each lattice type."""
    mesher = LatticeMesher()
    # Use a small resolution for speed, but thick enough to capture most types
    # re_entrant and truncated_cube might need higher resolution normally,
    # but 10 should be enough to get at least one voxel.
    nodes, cells = mesher.generate_voxel_mesh(
        nx=1, ny=1, nz=1, 
        resolution=10, 
        lattice_type=l_type, 
        thickness=0.3
    )
    
    assert len(nodes) > 0
    assert len(cells) > 0
    # Check bounds
    assert np.min(nodes) >= 0.0
    assert np.max(nodes) <= 1.0

def test_unknown_lattice():
    """Verify that unknown lattice types raise a ValueError."""
    with pytest.raises(ValueError, match="Unknown lattice type"):
        get_lattice_struts("invalid_type")
