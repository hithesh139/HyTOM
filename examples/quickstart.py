"""Quick start: multiscale MBB beam optimization with the bundled demo surrogate.

Runs on a laptop CPU in a few minutes. Usage (from the repository root):

    python examples/quickstart.py
    python examples/quickstart.py --nn-model-dir path/to/your/neural_surrogate_model --full

The default model in examples/models/demo_neohookean is a small surrogate fitted to an
analytic Neo-Hookean lattice law (see scripts/make_demo_surrogate.py). Point
--nn-model-dir at a surrogate trained on homogenization data for real designs.
"""

import argparse
import os
import sys

import jax.numpy as jnp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)  # makes the top-level problems/ package importable

from hytom.macroscale import (  # noqa: E402
    NeuralApp,
    NeuralHyperelasticSolver,
    NeuralMaterialConfig,
    NeuralOptimizationConfig,
    ProblemConfig,
    SolverConfig,
)
from hytom.macroscale.fea import FEAModel  # noqa: E402
from hytom.macroscale.filtering import DensityFilter  # noqa: E402
from hytom.macroscale.mapping import LatticeMapper  # noqa: E402
from problems.problems import get_problem_setup  # noqa: E402

DEMO_MODEL = os.path.join(REPO_ROOT, "examples", "models", "demo_neohookean")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nn-model-dir", default=DEMO_MODEL)
    ap.add_argument("--out", default="RESULTS/quickstart")
    ap.add_argument("--optimizer", default="OC", choices=["OC", "MMA"])
    ap.add_argument("--full", action="store_true", help="Use the full MBB_BEAM size from problems/benchmark")
    args = ap.parse_args()

    if args.full:
        prob_cfg = ProblemConfig.load_from_registry("MBB_BEAM", output_folder=args.out)
        pitch, steps, iters = 20.0, 5, 15
    else:
        # A small beam so the example finishes quickly on CPU.
        prob_cfg = ProblemConfig(name="MBB_BEAM", lx=240.0, ly=40.0, lz=20.0, nx=12, ny=2, nz=1,
                                 load_mag=-2.0, output_folder=args.out)
        pitch, steps, iters = 20.0, 2, 5

    nodes, conn, fixed_dofs, f_ext, load_func = get_problem_setup("MBB_BEAM", prob_cfg)

    opt_cfg = NeuralOptimizationConfig(
        target_vol=0.5,
        filter_radius=1.5 * pitch,
        optimizer_type=args.optimizer,
        lattice_pitch=pitch,
        n_load_steps=steps,
        max_iter_per_step=iters,
        penalty_init=3.0,  # equal to `penalty`, so the graded design keeps the physical p=1 (no continuation)
        synthesis_lattice="bcc",
        synthesis_smooth=False,  # smoothed .ply export needs the optional pyvista extra
    )
    solve_cfg = SolverConfig(max_iter=2000)
    mat_cfg = NeuralMaterialConfig(nn_model_dir=args.nn_model_dir)

    fea = FEAModel(nodes, conn)
    solver = NeuralHyperelasticSolver(fea, mat_cfg, solve_cfg, jnp.asarray(fixed_dofs))
    mapper = LatticeMapper(nodes, conn, prob_cfg.lx, prob_cfg.ly, prob_cfg.lz, pitch)
    filt = DensityFilter(prob_cfg.lx, prob_cfg.ly, prob_cfg.lz, pitch, opt_cfg.filter_radius)

    app = NeuralApp(solver, mapper, filt, opt_cfg, prob_cfg, output_dir=args.out)
    rho = app.run(jnp.asarray(f_ext), load_func=load_func)

    print(f"\nDone. Mean density {float(jnp.mean(rho)):.3f}; results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
