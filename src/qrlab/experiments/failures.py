"""What helps after a run that failed: which part of the app its reason points at (22.22).

The reason itself is the run's own text, shown as recorded. Only the button beside it depends on
this reading of the text, so a wrong guess costs one click and never hides the reason.
"""

from __future__ import annotations

import re

__all__ = ["HELPS", "failure_help"]

HELPS = ("ledger", "data", "files", "settings")
"""What may help: repair the ledger, get data, choose a file again, or change the settings."""

_SIGNS = (
    ("ledger", re.compile(r"repair the ledger")),
    ("data", re.compile(
        r"no stored |missing source data|\[inputs\] for \w+: .* need |not in the store|"
        r"input [\w.]+: \S*[\\/]data[\\/]raw[\\/].* does not exist"
    )),
    ("files", re.compile(r"does not exist|FileNotFoundError|No such file")),
)  # fmt: skip


def failure_help(reason: str) -> str:
    """Return the one of :data:`HELPS` that a failed run's reason points at."""
    return next((name for name, sign in _SIGNS if sign.search(reason)), "settings")
