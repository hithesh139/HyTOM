"""
Regression test for the single-scale SolidApp pipeline.

Runs a small 3D MBB beam (12x4x2 hexahedra, compressible Neo-Hookean via a
one-term Ogden law with alpha=2) through all three phases of SolidApp with the
OC optimizer, then compares the final compliance, volume fraction and last
objective value against stored reference values.

The load is chosen so the beam deflects about 10% of its depth, which keeps the
problem in the geometrically nonlinear regime while still converging quickly.

To regenerate the reference values after an intentional change in behaviour:

    HYTOM_UPDATE_REFERENCE=1 pytest tests/test_solid_app_regression.py
"""
import json
import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from hytom.macroscale import (
    FEAModel,
    ProblemConfig,
    SolidApp,
    SolidHyperelasticSolver,
    SolidMaterialConfig,
    SolidOptimizationConfig,
    SolverConfig,
)
from hytom.macroscale.filtering import DensityFilter
from problems.problems import get_problem_setup

REFERENCE_FILE = Path(__file__).parent / "data" / "solid_mbb_reference.json"

# Problem definition: unit-sized elements so the filter grid matches the mesh.
NX, NY, NZ = 12, 4, 2
LOAD_MAG = -0.05
TARGET_VOL = 0.5


def _run_small_mbb(output_dir: str) -> dict:
    prob_cfg = ProblemConfig(
        name="MBB_BEAM", nx=NX, ny=NY, nz=NZ,
        lx=float(NX), ly=float(NY), lz=float(NZ),
        load_mag=LOAD_MAG, bc_type="FORCE",
    )
    nodes, conn, fixed_dofs, f_ext, load_func = get_problem_setup("MBB_BEAM", prob_cfg)

    fea = FEAModel(nodes, conn)
    mat_cfg = SolidMaterialConfig(mus=jnp.array([1.0]), alphas=jnp.array([2.0]), K=10.0)
    solve_cfg = SolverConfig(max_iter=3000, tol=1e-6, solver_type="LBFGS", bc_type="FORCE")
    solver = SolidHyperelasticSolver(fea, mat_cfg, solve_cfg, jnp.array(fixed_dofs))
    filter_obj = DensityFilter(width=float(NX), height=float(NY), length=float(NZ), pitch=1.0, radius=1.5)

    # beta_max == beta_init keeps the projection fixed, so the final physical
    # density is _get_phys(rho, beta_init). The penalty still ramps 1 -> 3.
    opt_cfg = SolidOptimizationConfig(
        target_vol=TARGET_VOL, optimizer_type="OC", design_type="BINARY",
        n_load_steps=2, max_iter_per_step=10,
        beta_init=1.0, beta_max=1.0,
        save_vtu=False, debug_mode=True,
    )

    stdout, stderr = sys.stdout, sys.stderr
    try:
        # BaseTopologyApp redirects stdout/stderr to its own logger.
        app = SolidApp(solver, filter_obj, opt_cfg, prob_cfg=prob_cfg, output_dir=output_dir)
        rho_des = app.run(jnp.array(f_ext), load_func=lambda s: jnp.array(load_func(s)))
    finally:
        sys.stdout, sys.stderr = stdout, stderr

    rho_phys = app._get_phys(rho_des, opt_cfg.beta_init)
    u = app.u_global
    return {
        "compliance": float(jnp.dot(jnp.array(f_ext), u)),
        "volume_fraction": float(jnp.mean(rho_phys)),
        "final_objective": float(app.obj_history[-1]),
        "max_displacement": float(jnp.max(jnp.abs(u))),
        "n_obj_evals": len(app.obj_history),
        "rho_shape": list(rho_des.shape),
        "rho_min": float(jnp.min(rho_des)),
        "rho_max": float(jnp.max(rho_des)),
    }


@pytest.fixture(scope="module")
def mbb_result(tmp_path_factory):
    return _run_small_mbb(str(tmp_path_factory.mktemp("solid_mbb")))


def test_solid_mbb_matches_reference(mbb_result):
    if os.environ.get("HYTOM_UPDATE_REFERENCE") == "1":
        REFERENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE_FILE.write_text(json.dumps(mbb_result, indent=2) + "\n")
        pytest.skip(f"Reference values written to {REFERENCE_FILE}")

    ref = json.loads(REFERENCE_FILE.read_text())

    assert mbb_result["rho_shape"] == [NX * NY * NZ]
    assert mbb_result["n_obj_evals"] == ref["n_obj_evals"]

    np.testing.assert_allclose(mbb_result["compliance"], ref["compliance"], rtol=1e-3)
    np.testing.assert_allclose(mbb_result["final_objective"], ref["final_objective"], rtol=1e-3)
    np.testing.assert_allclose(mbb_result["max_displacement"], ref["max_displacement"], rtol=1e-3)
    np.testing.assert_allclose(mbb_result["volume_fraction"], ref["volume_fraction"], atol=1e-4)


def test_solid_mbb_physical_sanity(mbb_result):
    """Checks that hold regardless of the stored reference values."""
    # Volume constraint is met.
    assert abs(mbb_result["volume_fraction"] - TARGET_VOL) < 1e-3
    # Downward load does positive work on the structure.
    assert mbb_result["compliance"] > 0.0
    assert np.isfinite(mbb_result["compliance"])
    # Design variables respect their bounds.
    assert 0.0 <= mbb_result["rho_min"] <= mbb_result["rho_max"] <= 1.0
