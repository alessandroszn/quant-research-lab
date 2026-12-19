"""Reading one number out of a table in the tests."""

from __future__ import annotations

import pandas as pd


def number(frame: pd.DataFrame, row: object, column: str) -> float:
    """Return the number in a row and a column, each given by its label."""
    return float(frame[column].to_numpy(dtype=float)[list(frame.index).index(row)])
