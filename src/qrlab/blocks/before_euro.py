r"""The euro before 1999: a currency to look back in, always stated (design note 22.16, A1).

The ECB's reference rates start on 4 January 1999, so a result in euros that converts anything
starts there. Nobody could hold a euro before; a longer history needs a choice of what stood for
it, and the choice changes the past:

- ``"none"``: no history before 1999, the default;
- ``"ecu"``: the ECU, a basket of European currencies that became the euro one to one. The BIS's
  euro-area rate is the ECU (:mod:`qrlab.data.bis`);
- ``"mark"``: the Deutsche Mark, at its fixed rate of 1.95583 a euro;
- ``"lira"``: the Italian lira, at its fixed rate of 1,936.27 a euro. It lost value against the
  others, so the same foreign asset looks better in it.

:func:`extend_fx` puts the BIS's month-end rates from June 1974 to December 1998 in front of the
ECB's, and :func:`extend_hicp` the consumer prices of the choice (Germany's, Italy's, or from 1990
the euro area's) in front of the HICP, which starts in January 1996. The months from January 1999
(prices: from January 1996) are the same as without the choice, to the last digit.

A block published in an old currency (the German bonds in marks, the Belgian in francs) is
converted from it before 1999: with the lira as the euro, a mark's change against the lira counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

import pandas as pd

from qrlab.blocks.catalogue import BuildingBlock
from qrlab.core.errors import ValidationError
from qrlab.data.bis import BIS_CPI_DATASET, BIS_FX_DATASET
from qrlab.data.ecb import FX_DATASET
from qrlab.data.provenance import Dataset

__all__ = [
    "EURO_BEFORE_1999",
    "EURO_HISTORY_FROM",
    "NO_EURO_HISTORY",
    "check_euro_history",
    "euro_history_datasets",
    "extend_fx",
    "extend_hicp",
    "with_euro_history",
]

NO_EURO_HISTORY = "none"
EURO_BEFORE_1999: Mapping[str, str] = MappingProxyType({"ecu": "XM", "mark": "DE", "lira": "IT"})
"""What can stand for the euro before 1999 -> its column in the BIS's files."""
EURO_HISTORY_FROM = pd.Timestamp("1974-06-30")
"""The first month end used, for every choice: the first of the BIS's euro-area rate."""
_FIRST_EURO_MONTH = pd.Timestamp("1999-01-31")
_LEGACY = {"DEM": ("DE", 1.95583), "BEF": ("BE", 40.3399)}
"""Old currency of some blocks -> the BIS's column and the fixed rate per euro."""
_HICP_DATASET = "hicp_euro_area"


def check_euro_history(choice: str) -> str:
    """Return ``choice``, or raise if it is not ``"none"`` or in :data:`EURO_BEFORE_1999`."""
    if choice != NO_EURO_HISTORY and choice not in EURO_BEFORE_1999:
        known = [NO_EURO_HISTORY, *EURO_BEFORE_1999]
        raise ValidationError(f"euro_before_1999 must be one of {known}, got {choice!r}")
    return choice


def extend_fx(ecb: pd.DataFrame, bis: pd.DataFrame, *, euro: str) -> pd.DataFrame:
    r"""Return the ECB's daily rates with month-end ones from June 1974 in front.

    ``ecb`` holds units of each currency per euro; ``bis`` units per US dollar
    (:func:`qrlab.data.bis.parse_bis_fx`). Before January 1999 a euro is worth

    .. math:: q_c = u_c / u_{euro}, \qquad q_{USD} = 1 / u_{euro},

    with :math:`u_{euro}` the euros per dollar of the choice. Two columns are added, ``DEM`` and
    ``BEF``, the old currencies of some blocks, constant from 1999; the mark is left out when it is
    the choice. A currency the BIS file read here lacks stays missing before 1999.
    """
    area = EURO_BEFORE_1999[check_euro_history(euro)]
    first = pd.Timestamp(ecb.index[0])
    if first + pd.offsets.MonthEnd(0) != _FIRST_EURO_MONTH:
        raise ValidationError(f"the ECB rates must start in January 1999, not {first:%Y-%m-%d}")
    past = bis.loc[EURO_HISTORY_FROM : _FIRST_EURO_MONTH - pd.offsets.MonthEnd(1)]
    whole = pd.date_range(EURO_HISTORY_FROM, _FIRST_EURO_MONTH - pd.offsets.MonthEnd(1), freq="ME")
    if not past.index.equals(whole) or past[area].isna().any():
        raise ValidationError(f"the BIS rates of {area} lack a month from June 1974 to 1998")
    per_dollar = past[area]
    old = pd.DataFrame(index=past.index)
    for code in ecb.columns:
        if code == "USD":
            old[code] = 1.0 / per_dollar
        elif code in past.columns:
            old[code] = past[code] / per_dollar
    old = old.reindex(columns=ecb.columns)
    new = ecb.copy()
    for code, (column, fixed) in _LEGACY.items():
        if column != area:
            old[code] = fixed * past[column] / per_dollar
            new[code] = fixed
    return pd.concat([old, new])


def extend_hicp(hicp: pd.Series, cpi: pd.DataFrame, *, euro: str) -> pd.Series:
    """Return the HICP with the consumer prices of the choice chained in front of it.

    ``cpi`` holds the BIS's indices (:func:`qrlab.data.bis.parse_bis_cpi`). They are scaled to
    meet the HICP in its first month, so that every inflation from the next month is the HICP's.
    The ECB's file lists the months from 1990 to 1995 without a value: they are left out.
    """
    hicp = hicp.loc[hicp.first_valid_index() :]
    area = EURO_BEFORE_1999[check_euro_history(euro)]
    join = pd.Timestamp(hicp.index[0])
    past = cpi[area].loc[EURO_HISTORY_FROM:join].dropna()
    if past.empty or past.index[-1] != join:
        raise ValidationError(f"no consumer prices of {area} for {join:%Y-%m}, to join the HICP")
    scaled = past * (float(hicp.iloc[0]) / float(past.iloc[-1]))
    out: pd.Series = pd.concat([scaled.iloc[:-1], hicp])
    out.name = hicp.name
    return out


def euro_history_datasets(
    needed: Sequence[str], blocks: Sequence[BuildingBlock], *, euro: str, converted: bool
) -> list[str]:
    """Return the datasets the choice adds to ``needed``, those of a request on ``blocks``.

    ``converted`` says that the request has a currency (it is not native). A block in an old
    currency that is not the choice then needs the exchange rates even in euros.
    """
    if check_euro_history(euro) == NO_EURO_HISTORY:
        return []
    out = []
    old = {b.legacy_currency for b in blocks if b.legacy_currency is not None}
    own = {code for code, (column, _) in _LEGACY.items() if column == EURO_BEFORE_1999[euro]}
    if converted and (FX_DATASET in needed or old - own):
        out += [FX_DATASET, BIS_FX_DATASET]
    if _HICP_DATASET in needed:
        out.append(BIS_CPI_DATASET)
    return out


def with_euro_history(datasets: Mapping[str, Dataset], *, euro: str) -> Mapping[str, Dataset]:
    """Return ``datasets`` with the exchange rates and the HICP extended by the choice.

    ``"none"`` returns them unchanged. Each is extended when its BIS file is there too.
    """
    if check_euro_history(euro) == NO_EURO_HISTORY:
        return datasets
    out = dict(datasets)
    if FX_DATASET in datasets and BIS_FX_DATASET in datasets:
        fx = datasets[FX_DATASET]
        rates = extend_fx(fx.data, datasets[BIS_FX_DATASET].data, euro=euro)
        out[FX_DATASET] = replace(fx, data=rates, available_from=None, status=None)
    if _HICP_DATASET in datasets and BIS_CPI_DATASET in datasets:
        prices = datasets[_HICP_DATASET]
        index = extend_hicp(prices.data["HICP"], datasets[BIS_CPI_DATASET].data, euro=euro)
        out[_HICP_DATASET] = replace(
            prices, data=index.to_frame("HICP"), available_from=None, status=None
        )
    return out
