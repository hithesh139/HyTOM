"""Build a small demo neural surrogate so HyTOM runs from a fresh clone.

The dissertation surrogates are trained on micro-FEA homogenization data of
TPU70A lattices (see docs/tutorials/01_homogenization.md and 02_training.md).
That data is large and is not in the repository. This script instead trains a
small surrogate on an *analytic* stand-in:

    Psi(E, vf) = vf**2 * Psi_NH(E)

where Psi_NH is a compressible Neo-Hookean energy and vf**2 is the
Gibson-Ashby scaling for bending-dominated lattices. It is meant for smoke
tests, tutorials and CI, not for reproducing dissertation results.

Usage:
    python scripts/make_demo_surrogate.py                 # writes examples/models/demo_neohookean
    python scripts/make_demo_surrogate.py --epochs 600 --out my_model
"""

import argparse
import os
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from hytom.neural.dataset import HomogenizationDataset
from hytom.neural.surrogate import SurrogateModel

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_OUT = os.path.join(REPO_ROOT, "examples", "models", "demo_neohookean")

# Units: N, mm, MPa. Roughly a soft TPU (E ~ 4.4 MPa, nu = 0.45).
MU = 1.5
LAM = 13.5


def psi_neohookean(E_green):
    C = 2.0 * E_green + jnp.eye(3)
    J = jnp.sqrt(jnp.linalg.det(C))
    lnJ = jnp.log(J)
    return 0.5 * MU * (jnp.trace(C) - 3.0) - MU * lnJ + 0.5 * LAM * lnJ**2


def psi_lattice(E_green, vf):
    return vf**2 * psi_neohookean(E_green)


def make_dataset(n_samples: int, max_strain: float, seed: int):
    rng = np.random.default_rng(seed)
    # Random displacement gradients, mixed with pure modes so small strains are well covered.
    amp = rng.uniform(0.0, max_strain, size=(n_samples, 1, 1))
    H = rng.uniform(-1.0, 1.0, size=(n_samples, 3, 3)) * amp
    F = np.eye(3)[None] + H
    E = 0.5 * (np.einsum("nki,nkj->nij", F, F) - np.eye(3)[None])
    vf = rng.uniform(0.05, 1.0, size=(n_samples,))

    psi_and_S = jax.jit(jax.vmap(jax.value_and_grad(psi_lattice)))
    Psi, S = psi_and_S(jnp.asarray(E), jnp.asarray(vf))
    # Symmetrize the gradient with respect to E (S is symmetric for a symmetric E).
    S = 0.5 * (S + jnp.swapaxes(S, 1, 2))
    return {"E": E, "vf": vf, "Psi": np.asarray(Psi), "PK2": np.asarray(S), "F": F}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output model directory")
    ap.add_argument("--samples", type=int, default=6000)
    ap.add_argument("--max-strain", type=float, default=0.3, help="Max displacement-gradient amplitude")
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32, 32])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = make_dataset(args.samples, args.max_strain, args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        npz = os.path.join(tmp, "training_data.npz")
        np.savez(npz, **data)
        dataset = HomogenizationDataset(npz)

        surrogate = SurrogateModel(hidden_dims=args.hidden, learning_rate=2e-3, seed=args.seed)
        best = surrogate.train(dataset, output_dir=None, epochs=args.epochs, batch_size=256, resume=False)

    surrogate.opt_state_to_save = None  # keep the committed model small
    surrogate.history = None
    surrogate.save(args.out)
    print(f"Best validation loss: {best:.3e}")

    # Quick physics check against the analytic energy.
    test = make_dataset(500, args.max_strain, args.seed + 1)
    st = surrogate.norm_stats
    E_n = jnp.asarray(test["E"]) / st["E_scale"]
    vf_n = (jnp.asarray(test["vf"])[:, None] - st["vf_min"]) / st["vf_range"]
    psi_n, _ = surrogate.predict(E_n, vf_n)
    psi_pred = np.asarray(psi_n).ravel() * st["Psi_range"] + st["Psi_min"]
    rel = np.linalg.norm(psi_pred - test["Psi"]) / np.linalg.norm(test["Psi"])
    print(f"Relative energy error on held-out samples: {rel:.3%}")


if __name__ == "__main__":
    main()
