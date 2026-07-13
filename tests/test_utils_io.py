import pytest
import os
import numpy as np
from hytom.utils.io import IOUtils
from hytom.macroscale.config import ProblemConfig

def test_generate_filename():
    """Verify standard filename generation logic."""
    fname = IOUtils.generate_filename(
        lattice_type="bcc",
        thickness=0.2, # relative
        domain_size=100.0,
        nx=5, ny=1, nz=1,
        res=10,
        suffix="test",
        extension=".vtu"
    )
    # unit_cell_size = 100/5 = 20
    # phys_thickness = 0.2 * 20 = 4.0
    assert "bcc_4.000_100.0_5x1x1_10_test.vtu" == fname

def test_problem_config_registry():
    """Verify that ProblemConfig can load from registry or fallback."""
    # Test fallback
    cfg = ProblemConfig.load_from_registry("NON_EXISTENT_PROB", lx=200.0)
    assert cfg.name == "NON_EXISTENT_PROB"
    assert cfg.lx == 200.0
    
    # Test specific field override
    cfg_mbb = ProblemConfig.load_from_registry("MBB", nx=123)
    assert cfg_mbb.nx == 123
    # Check that it filtered invalid fields (if any passed via PROBLEM_DEFAULTS)

def test_save_voxel_mesh(tmp_path):
    """Smoke test for raw voxel mesh export."""
    points = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0], [0,0,1], [1,0,1], [1,1,1], [0,1,1]])
    cells = np.array([[0,1,2,3,4,5,6,7]])
    
    out_dir = tmp_path / "exports"
    IOUtils.save_voxel_mesh(points, cells, "test.vtu", str(out_dir))
    
    assert os.path.exists(out_dir / "test.vtu")

def test_write_pvd(tmp_path):
    """Verify PVD collection file generation."""
    out_dir = tmp_path / "pvd_test"
    os.makedirs(out_dir)
    files = ["step0.vtu", "step1.vtu"]
    times = [0.0, 1.0]
    
    IOUtils.write_pvd(str(out_dir), "simulation", files, times)
    
    pvd_file = out_dir / "simulation.pvd"
    assert os.path.exists(pvd_file)
    with open(pvd_file, "r") as f:
        content = f.read()
        assert 'step0.vtu' in content
        assert 'timestep="1.0"' in content
