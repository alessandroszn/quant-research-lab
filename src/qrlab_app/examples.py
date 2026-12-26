"""Where the program's examples are (design note 14.6b, R5).

From a source checkout, the repository itself holds them. The Windows program ships them under
``examples/`` in its bundle (``packaging/qrlab.spec``), an installed package under ``shipped/``
next to this module (``pyproject.toml``): both in the repository's layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

from qrlab.experiments.examples import is_example_source

__all__ = ["examples_source"]


def examples_source() -> Path | None:
    """Return the folder holding the examples, or None when this installation has none."""
    bundle = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and bundle is not None:
        base = Path(bundle) / "examples"
    else:
        here = Path(__file__).resolve()
        installed = here.parent / "shipped"
        base = installed if installed.is_dir() else here.parents[2]  # src/qrlab_app -> the repo
    return base if is_example_source(base) else None
