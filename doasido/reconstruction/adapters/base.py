"""Adapter framework for foundation-model dependencies.

Each external model (SAM 3, SAM 3D, MoGe, HaWoR, BootsTAPIR, GeoCalib) lives
behind a thin adapter with a fixed interface. Adapters lazy-import their heavy
dependency only when instantiated, so importing `doasido` never requires a GPU
or any model weights. If a dependency is missing the error message says exactly
what to install and where to put weights.

Swap any adapter for a mock (see mocks.py) to run the full pipeline on synthetic
data with no weights, which is how the test suite exercises the orchestration.
"""

from __future__ import annotations

import importlib
from typing import Any


class MissingDependency(RuntimeError):
    pass


def require(module: str, pip_hint: str, weights_hint: str | None = None) -> Any:
    """Import `module` or raise a MissingDependency with actionable instructions."""
    try:
        return importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - we want to surface any import failure
        msg = [
            f"Optional dependency '{module}' is not available ({exc}).",
            f"Install it with: {pip_hint}",
        ]
        if weights_hint:
            msg.append(f"Then download weights: {weights_hint}")
        raise MissingDependency("\n".join(msg)) from exc


class Adapter:
    """Marker base so the pipeline can type-check what it was handed."""

    name: str = "adapter"
