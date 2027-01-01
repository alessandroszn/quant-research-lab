"""A process of the ledger's tests, in a module of its own.

A spawned process imports the function it runs by its module's name. ``tests`` is on pytest's
path, so this module is found however pytest was started; a function of a test file is not.
"""

from __future__ import annotations

from pathlib import Path

from qrlab.experiments.ledger import append_trial, count_trials


def add_trials(folder: str, writer: int, lines: int) -> None:
    """Write ``lines`` entries of one writer, reading the ledger after each."""
    for number in range(lines):
        append_trial(Path(folder), name=f"run-{writer}", config_sha256=f"{writer}-{number}",
                     status="success", when="2026-12-31T10:00:00+00:00")  # fmt: skip
        count_trials(Path(folder), "run-0")  # a reader among the writers
