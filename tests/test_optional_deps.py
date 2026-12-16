"""Checks that HyTOM works on a minimal (CPU, no-visualization) install."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMO_MODEL = os.path.join(REPO_ROOT, "examples", "models", "demo_neohookean")

# Makes the listed modules unimportable in a child interpreter, as if not installed.
_BLOCKER = textwrap.dedent(
    """
    import importlib.abc, sys
    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split('.')[0] in {blocked!r}:
                raise ImportError(f"No module named {{name!r}} (blocked for test)")
            return None
    sys.meta_path.insert(0, _Block())
    """
)


def _run_without(blocked, body):
    code = _BLOCKER.format(blocked=set(blocked)) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)


def test_import_without_pyvista_or_pyamg():
    res = _run_without(
        ["pyvista", "pyamg", "trame", "plotly"],
        """
        import hytom
        import hytom.geometry, hytom.microscale, hytom.neural, hytom.utils
        print("IMPORT_OK")
        """,
    )
    assert "IMPORT_OK" in res.stdout, res.stderr


def test_missing_pyvista_gives_install_hint():
    res = _run_without(
        ["pyvista"],
        """
        from hytom.utils.optional import require_pyvista
        try:
            require_pyvista("a test")
        except ImportError as e:
            print("MSG:", e)
        """,
    )
    assert "HyTOM[viz]" in res.stdout, res.stdout + res.stderr


def test_demo_surrogate_matches_analytic_energy():
    import jax.numpy as jnp

    from hytom.neural.surrogate import SurrogateModel

    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    from make_demo_surrogate import make_dataset

    model = SurrogateModel()
    model.load(DEMO_MODEL)
    assert model.params is not None and model.norm_stats is not None

    data = make_dataset(200, 0.3, seed=123)
    st = model.norm_stats
    E_n = jnp.asarray(data["E"]) / st["E_scale"]
    vf_n = (jnp.asarray(data["vf"])[:, None] - st["vf_min"]) / st["vf_range"]
    psi_n, _ = model.predict(E_n, vf_n)
    psi = np.asarray(psi_n).ravel() * st["Psi_range"] + st["Psi_min"]
    rel = np.linalg.norm(psi - data["Psi"]) / np.linalg.norm(data["Psi"])
    assert rel < 0.1


@pytest.mark.slow
def test_quickstart_runs(tmp_path):
    res = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "examples", "quickstart.py"), "--out", str(tmp_path / "qs")],
        capture_output=True, text=True, timeout=900,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert (tmp_path / "qs" / "optimized_lattice_raw.vtu").exists()
