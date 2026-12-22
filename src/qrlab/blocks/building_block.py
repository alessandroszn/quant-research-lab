"""What a building block is (design note 14.1): its names, its sources and how it is built.

The catalogue (:mod:`qrlab.blocks.catalogue`) lists them; this module holds the class and the two
readers most of them use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pandas as pd

from qrlab.blocks.series import market_returns, published_returns
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Dataset

__all__ = ["ZERO_DURATION", "Build", "BuildingBlock", "market", "published"]

Build = Callable[[Mapping[str, Dataset]], pd.Series]
"""How a block's returns are built from its datasets."""
ZERO_DURATION = "a zero has a longer duration than a coupon-bond index of the same maturity"
"""What the method of every bond model says."""


@dataclass(frozen=True)
class BuildingBlock:
    """One asset class with its sources and how its returns are built.

    ``first_month`` is the first period the source can give (``YYYY-MM``, or ``YYYY`` for an
    annual block), for the catalogue and the coverage table; a run uses the periods its files
    actually hold. ``deflator``, when given, builds the block's own inflation for real terms
    (JST's CPI of the same country); otherwise real terms use the euro-area HICP.
    """

    id: str
    name_en: str
    name_it: str
    asset_class: str  # equity, government_bond, cash or inflation; see OWN_ASSET_CLASSES
    currency: str  # as published
    datasets: tuple[str, ...]
    construction: str  # "published", "model" or OWN
    method: str
    first_month: str
    build: Build = field(repr=False, compare=False)
    frequency: Frequency = Frequency.MONTHLY
    deflator: Callable[[Mapping[str, Dataset]], pd.Series] | None = field(
        default=None, repr=False, compare=False
    )
    legacy_currency: str | None = None
    """The old currency of a euro block's returns before 1999 (``DEM``, ``BEF``)."""

    def returns(self, datasets: Mapping[str, Dataset]) -> pd.Series:
        """Return the block's returns in its own currency (named after the block)."""
        missing = [name for name in self.datasets if name not in datasets]
        if missing:
            raise ValidationError(f"{self.id}: missing source data {missing}")
        return self.build(datasets).rename(self.id)


def market(dataset: str) -> Build:
    """Return the reader of a Ken French market, ``Mkt-RF + RF``."""
    return lambda data: market_returns(data[dataset].data)


def published(dataset: str, column: str) -> Build:
    """Return the reader of one column of returns, as published."""
    return lambda data: published_returns(data[dataset].data, column)
