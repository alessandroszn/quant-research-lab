"""Building blocks of the Portfolio Lab: asset classes with a monthly history (design 14.1).

A building block is an asset class (world equities, euro government bonds, euro cash), never a
single stock: an index proxy as published, or a model with the model named. This package keeps
the catalogue (:mod:`qrlab.blocks.catalogue`), builds each block's monthly returns from parsed
source data (:mod:`qrlab.blocks.series`), and gives the history of chosen blocks in one
currency, nominal or real (:mod:`qrlab.blocks.history`). It reads no files and uses no network:
the experiment kind ``asset_history`` parses the inputs and records their provenance. Since
15.2, :mod:`qrlab.blocks.mapping` says the funds of a real portfolio in blocks.
"""

from qrlab.blocks.catalogue import (
    BOND_MATURITIES,
    CATALOGUE,
    JST_COUNTRIES,
    OWN,
    OWN_ASSET_CLASSES,
    BuildingBlock,
    block,
    check_own_key,
    own_block,
)
from qrlab.blocks.history import (
    FX_DATASET,
    HICP_DATASET,
    NATIVE,
    BlockHistory,
    block_returns,
    needed_datasets,
    request_inflation,
)
from qrlab.blocks.mapping import (
    CASH_TABLE,
    SHARE_TOLERANCE,
    UNMAPPED,
    BlockMapping,
    BlockWeights,
    Suggestion,
    block_weights,
    cash_left_out,
    fund_left_out,
    fund_ter,
    parse_block_mapping,
    suggest_blocks,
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
    monthly_curve_bond_returns,
    price_returns,
    zero_coupon_returns,
)

__all__ = [
    "BOND_MATURITIES",
    "CASH_TABLE",
    "CATALOGUE",
    "DAYS_PER_YEAR",
    "ESTR_START",
    "FX_DATASET",
    "HICP_DATASET",
    "JST_COUNTRIES",
    "NATIVE",
    "OWN",
    "OWN_ASSET_CLASSES",
    "SHARE_TOLERANCE",
    "UNMAPPED",
    "BlockHistory",
    "BlockMapping",
    "BlockWeights",
    "BuildingBlock",
    "Suggestion",
    "block",
    "block_returns",
    "block_weights",
    "bond_returns",
    "cash_left_out",
    "cash_returns",
    "check_own_key",
    "convert_returns",
    "deflate",
    "fund_left_out",
    "fund_ter",
    "inflation_returns",
    "market_returns",
    "month_end_observations",
    "monthly_curve_bond_returns",
    "needed_datasets",
    "own_block",
    "parse_block_mapping",
    "price_returns",
    "request_inflation",
    "suggest_blocks",
    "zero_coupon_returns",
]
