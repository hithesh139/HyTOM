import pytest
import numpy as np
from hytom.geometry.mesh import LatticeMesher

@pytest.fixture
def mesher():
    """Setup a standard lattice mesher."""
    return LatticeMesher(domain_size=1.0)

def test_lattice_bcc(mesher):
    """Verify BCC unit cell generation via voxels."""
    # 1x1x1 unit cell, resolution 10
    nodes, cells = mesher.generate_voxel_mesh(nx=1, ny=1, nz=1, resolution=10, lattice_type='bcc', thickness=0.2)
    
    assert nodes.shape[0] > 0
    assert cells.shape[1] == 8 # Voxel mesh always has hexahedrons
    assert nodes.max() <= 1.0
    assert nodes.min() >= 0.0

def test_lattice_fcc(mesher):
    """Verify FCC unit cell generation."""
    nodes, cells = mesher.generate_voxel_mesh(nx=1, ny=1, nz=1, resolution=10, lattice_type='fcc', thickness=0.2)
    assert nodes.shape[0] > 0
    assert cells.shape[1] == 8
    
def test_mesh_properties(mesher):
    """Verify that the generated mesh has expected properties."""
    # Use higher resolution and thickness to ensure we get elements
    nodes, cells = mesher.generate_voxel_mesh(nx=1, ny=1, nz=1, resolution=10, lattice_type='simple_cubic', thickness=0.4)
    
    # Check voxel size consistency
    expected_vox_size = 1.0 / 10
    assert np.isclose(mesher.voxel_size, expected_vox_size)
    assert len(cells) > 0

def test_point_segment_distance():
    """Test the internal distance function (smoke test)."""
    from hytom.geometry.mesh import _point_segment_distance
    P = np.array([[0.5, 0, 0]])
    A = np.array([0, 0, 0])
    B = np.array([1, 0, 0])
    d = _point_segment_distance(P, A, B)
    assert np.isclose(d[0], 0.0)
    
    P2 = np.array([[0.5, 0.5, 0]])
    d2 = _point_segment_distance(P2, A, B)
    assert np.isclose(d2[0], 0.5)
