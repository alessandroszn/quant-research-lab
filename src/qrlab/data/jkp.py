"""Global Factor Data: share factors of single countries and regions (design note 22.22, D3).

Jensen, Kelly and Pedersen, *Is There a Replication Crisis in Finance?*, Journal of Finance 2023.

Terms (read 2026-12-31): the data are licensed under **CC BY-NC 4.0**: with the authors named, and
not for commercial use. The site offers the files as public downloads at fixed addresses.

For each area two files are read, both monthly and with capped value weights (the authors' choice:
no company weighs more than the NYSE's 80th percentile of size): the market, and the 13 **themes**,
each the average of the factors that measure the same thing (value, momentum, quality and so on).
Every return is in **dollars**: the market's above the US Treasury bill, a theme's the long side
minus the short one. A theme is signed as in the paper that found it, so a positive return is
what that paper would expect.

Limits, said wherever they are shown: no costs of trading, of borrowing shares or of taxes; few
companies in a small country's first years (Italy had 57 in January 1986); the themes were chosen by
looking at the past, mostly the American one.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.core.returns import ReturnKind
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "JKP_AREAS",
    "JKP_DATASETS",
    "JKP_MARKET",
    "JKP_THEMES",
    "SOURCE",
    "TERMS",
    "download_jkp",
    "jkp_dataset",
    "parse_jkp",
]

SOURCE = "jkp"
TERMS = (
    "Global Factor Data (Jensen, Kelly and Pedersen): CC BY-NC 4.0, not for commercial use; cite "
    "Jensen, Kelly and Pedersen (2023, Journal of Finance)"
)
JKP_AREAS: Mapping[str, str] = MappingProxyType(
    {
        "italy": "ita", "germany": "deu", "france": "fra", "united_kingdom": "gbr",
        "spain": "esp", "netherlands": "nld", "switzerland": "che", "sweden": "swe",
        "united_states": "usa", "japan": "jpn", "developed": "developed", "emerging": "emerging",
        "world": "world", "world_ex_us": "world_ex_us",
    }
)  # fmt: skip
"""Area -> its code in the files."""
JKP_MARKET = "mkt"
JKP_THEMES = (
    "accruals", "debt_issuance", "investment", "low_leverage", "low_risk", "momentum",
    "profit_growth", "profitability", "quality", "seasonality", "short_term_reversal", "size",
    "value",
)  # fmt: skip
"""The 13 themes, as the files name them."""
_FILES = {"market": JKP_MARKET, "themes": "all_themes"}
_WEIGHTS = "vw_cap"


def jkp_dataset(area: str, what: str) -> str:
    """Return the dataset name of an area's ``market`` or ``themes``."""
    return f"jkp_{JKP_AREAS[area]}_{what}"


JKP_DATASETS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {jkp_dataset(area, what): (area, what) for area in JKP_AREAS for what in _FILES}
)
"""Dataset -> its area and ``market`` or ``themes``."""


def _stem(dataset: str) -> str:
    area, what = JKP_DATASETS[dataset]
    return f"[{JKP_AREAS[area]}]_[{_FILES[what]}]_[monthly]_[{_WEIGHTS}]"


def download_jkp(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download one file into the raw store."""
    if dataset not in JKP_DATASETS:
        raise ParseError(f"unknown Global Factor Data dataset {dataset!r}")
    name = _stem(dataset).replace("[", "%5B").replace("]", "%5D")
    return download(
        fetcher, store, url=f"https://data.jkpfactors.com/public/{name}.zip", source=SOURCE,
        dataset=dataset, terms=TERMS, now=now,
    )  # fmt: skip


def parse_jkp(content: bytes, provenance: Provenance) -> Dataset:
    """Parse one file: column ``mkt``, or one column for each theme, simple monthly returns.

    A theme starts when its first factor does, and three areas have holes in their first years,
    when too few companies had the data (Italy's low leverage from November 1986 to April 1989):
    those months stay missing. A date given twice or another weighting raises.
    """
    dataset = provenance.dataset
    if provenance.source != SOURCE or dataset not in JKP_DATASETS:
        raise ParseError(f"no Global Factor Data file: {provenance.source}/{dataset}")
    area, what = JKP_DATASETS[dataset]
    names = (JKP_MARKET,) if what == "market" else JKP_THEMES
    found: dict[str, dict[str, float]] = {name: {} for name in names}
    said = {"location": JKP_AREAS[area], "freq": "monthly", "weighting": _WEIGHTS}
    for row in _rows(content, f"{_stem(dataset)}.csv"):
        if other := {k: row[k] for k, v in said.items() if row[k] != v}:
            raise ParseError(f"{dataset}: a row with {other}, expected {said}")
        values = found.get(row["name"])
        if values is None:
            raise ParseError(f"{dataset}: unknown factor {row['name']!r}")
        if row["date"] in values:
            raise ParseError(f"{dataset}, {row['name']}: {row['date']} is there twice")
        values[row["date"]] = _return(row["ret"], f"{dataset}, {row['name']}, {row['date']}")
    if empty := [name for name, values in found.items() if not values]:
        raise ParseError(f"{dataset}: no value for {empty}")
    return Dataset(
        data=pd.DataFrame({n: _monthly(v, f"{dataset}, {n}") for n, v in found.items()}),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RETURN,
        return_kind=ReturnKind.SIMPLE,
        currency=Currency("USD"),
        availability="Published about once a year, with the whole past computed again.",
        notes=(
            "Monthly returns in dollars, capped value weights: the market above the US Treasury "
            "bill, each theme long minus short; no costs.",
            "Source: Global Factor Data, Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0.",
        ),
    )


def _rows(content: bytes, name: str) -> list[dict[str, str]]:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if archive.namelist() != [name]:
                raise ParseError(f"the zip must hold {name} only, found {archive.namelist()}")
            text = archive.read(name).decode("utf-8-sig")
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid zip file") from exc
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    reader = csv.DictReader(io.StringIO(text))
    wanted = ("location", "name", "freq", "weighting", "date", "ret")
    if lacking := [c for c in wanted if c not in (reader.fieldnames or ())]:
        raise ParseError(f"the file lacks the columns {lacking}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ParseError("a row has another number of fields than the header")
    return rows


def _return(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ParseError(f"{what}: {text!r} is not a number") from None
    if not math.isfinite(value) or value <= -1.0:
        raise ParseError(f"{what}: {text} is not a monthly return")
    return value


def _monthly(found: Mapping[str, float], what: str) -> pd.Series:
    """Return a series by month end; a month the file skips is missing."""
    keys = sorted(found)
    try:
        index = pd.to_datetime(pd.Index(keys), format="%Y-%m-%d")
    except ValueError as exc:
        raise ParseError(f"{what}: not a date: {exc}") from exc
    months = pd.PeriodIndex(index, freq="M")
    if months.has_duplicates:
        raise ParseError(f"{what}: a month is there twice")
    whole = pd.period_range(months[0], months[-1], freq="M")
    values = pd.Series([found[k] for k in keys], index=months).reindex(whole)
    return values.set_axis(whole.to_timestamp(how="end").normalize())
