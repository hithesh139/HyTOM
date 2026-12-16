"""Helpers for optional third-party dependencies.

HyTOM's core (materials, FEA, homogenization, neural surrogates, optimization)
runs without these packages. Features that need them import them lazily through
the helpers here, so ``import hytom`` works on a minimal install.
"""

import importlib
from types import ModuleType

# Maps an import name to the pip extra that installs it.
_EXTRAS = {
    "pyvista": "viz",
    "pyamg": "amg",
}


def require(module_name: str, feature: str = "") -> ModuleType:
    """Import an optional dependency or raise an ImportError that says how to install it."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        extra = _EXTRAS.get(module_name)
        hint = f'pip install "HyTOM[{extra}]"' if extra else f"pip install {module_name}"
        what = f" for {feature}" if feature else ""
        raise ImportError(f"'{module_name}' is required{what}. Install it with: {hint}") from exc


def require_pyvista(feature: str = "surface smoothing and mesh export") -> ModuleType:
    return require("pyvista", feature)
