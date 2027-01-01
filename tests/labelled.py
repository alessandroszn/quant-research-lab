"""Shared test check: everything a run writes is labelled (design note 14.6b, R2 and R3)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.experiments import labels
from qrlab.experiments.headlines import HEADLINES, MAIN_CHARTS, headlines, main_chart

__all__ = ["assert_labelled"]


def assert_labelled(record: Mapping[str, Any], folder: Path) -> None:
    """Every table, column and scalar an example writes has a label (design note 14.6b, R2)."""
    kind = record["experiment"]["kind"]
    for file in record["outputs"]:
        if not file.endswith(".csv"):
            continue
        table = file[: -len(".csv")]
        assert labels.table_title(kind, table, "it"), f"{kind}/{table}: no title"
        header = (folder / file).read_text(encoding="utf-8").splitlines()[0].split(",")
        for column in header:
            label = labels.column_label(kind, table, column)
            assert label is not None, f"{kind}/{table}: column {column!r} has no label"
            assert bool(label.en) == bool(label.it) == bool(column), (kind, table, column)
    for name in record["scalars"]:
        assert labels.scalar_label(name) is not None, f"{kind}: scalar {name!r} has no label"
    # Every kind with headline numbers shows some, and its main chart's table has its columns.
    if kind in HEADLINES and record["status"] == "success":
        assert headlines(folder), f"{kind}: no headline number"
    if kind in MAIN_CHARTS:
        chart = MAIN_CHARTS[kind]
        table = chart.table_of([p.stem for p in folder.glob("*.csv")])
        frame = pd.read_csv(folder / f"{table}.csv", index_col=0)
        assert main_chart(kind, frame), f"{kind}: nothing to chart"
