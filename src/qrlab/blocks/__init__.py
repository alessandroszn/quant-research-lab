"""Building blocks of the Portfolio Lab: asset classes with a monthly history (design 14.1).

A building block is an asset class (world equities, euro government bonds, euro cash), never a
single stock: an index proxy as published, or a model with the model named. This package keeps
the catalogue (:mod:`qrlab.blocks.catalogue`), builds each block's monthly returns from parsed
source data (:mod:`qrlab.blocks.series`), and gives the history of chosen blocks in one
currency, nominal or real (:mod:`qrlab.blocks.history`). It reads no files and uses no network:
the experiment kind ``asset_history`` parses the inputs and records their provenance.
"""

from qrlab.blocks.catalogue import BOND_MATURITIES, CATALOGUE, BuildingBlock, block
from qrlab.blocks.history import (
    FX_DATASET,
    HICP_DATASET,
    NATIVE,
    BlockHistory,
    block_returns,
    needed_datasets,
)
from qrlab.blocks.series import (
    DAYS_PER_YEAR,
    ESTR_START,
    bond_returns,
    cash_returns,
    convert_returns,
    deflate,
    inflation_returns,
    market_returns,
    month_end_observations,
    zero_coupon_returns,
)

__all__ = [
    "BOND_MATURITIES",
    "CATALOGUE",
    "DAYS_PER_YEAR",
    "ESTR_START",
    "FX_DATASET",
    "HICP_DATASET",
    "NATIVE",
    "BlockHistory",
    "BuildingBlock",
    "block",
    "block_returns",
    "bond_returns",
    "cash_returns",
    "convert_returns",
    "deflate",
    "inflation_returns",
    "market_returns",
    "month_end_observations",
    "needed_datasets",
    "zero_coupon_returns",
]
