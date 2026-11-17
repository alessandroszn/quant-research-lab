"""Experiment kind ``asset_history``: the monthly history of chosen building blocks (14.1).

The first piece of the Portfolio Lab (``docs/design/level-14-plan.md``). For the chosen
building blocks (:mod:`qrlab.blocks`) it writes their monthly returns over the months they
share, in one currency, nominal or real:

- ``returns``: monthly simple returns, one column per block;
- ``growth``: the growth of 1 over the window (no costs, no taxes);
- ``coverage``: each block's name, source datasets, construction and its own first and last
  month in the requested terms;
- ``summary``: per block, the annualised geometric return and volatility, the worst drawdown
  and the worst 12-month return, from :mod:`qrlab.metrics`.

Every table is tagged ``descriptive``: history, no estimation and no choice. The inputs are
the source files of the chosen blocks, downloaded with ``qrlab fetch`` or by hand: Ken French
markets (``kf_us``, ``kf_developed``, ``kf_europe``, ``kf_emerging``), the ECB's reference rates
(``ecb_fx``), EONIA and €STR (``eonia``, ``estr``), the euro-area HICP (``hicp``) and the AAA
spot curve (``yc_<n>y``). A block is an index proxy or a model, never a fund: the notice says
so with every run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from qrlab.blocks import (
    BOND_MATURITIES,
    CATALOGUE,
    NATIVE,
    BlockHistory,
    block,
    block_returns,
    needed_datasets,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ecb import (
    FX_DATASET,
    parse_ecb_fx,
    parse_eonia,
    parse_estr,
    parse_hicp,
    parse_yield_curve,
)
from qrlab.data.ecb import SOURCE as ECB_SOURCE
from qrlab.data.ecb import TERMS as ECB_TERMS
from qrlab.data.ken_french import parse_ken_french
from qrlab.data.provenance import Dataset, Provenance
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, day, text
from qrlab.experiments.kinds._studies import ken_french_provenance, raw_provenance
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import Field, FieldKind, Help, InputSpec, KindSchema
from qrlab.metrics import annualised_geometric_return, annualised_volatility, max_drawdown

__all__ = ["INPUTS", "KIND", "SCHEMA"]

_CURVE = sorted({m for years in BOND_MATURITIES for m in (years - 1, years)})
INPUTS: Mapping[str, str] = {
    "kf_us": "F-F_Research_Data_Factors",
    "kf_developed": "Developed_3_Factors",
    "kf_europe": "Europe_3_Factors",
    "kf_emerging": "Emerging_5_Factors",
    "ecb_fx": FX_DATASET,
    "eonia": "eonia",
    "estr": "estr",
    "hicp": "hicp_euro_area",
    **{f"yc_{years}y": f"yc_aaa_spot_{years}y" for years in _CURVE},
}
"""Input name -> source dataset."""
_INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}
_HICP_LAG_DAYS = 17  # the HICP's availability is recorded but not used: a history is not a backtest
_PERIODS = 12

_NOTICE = (
    "Building blocks are index proxies or models, not funds: no fund costs, taxes or tracking "
    "error are included."
)
_BOND_NOTICE = (
    "Euro government bond blocks are a model: a constant-maturity zero-coupon bond on the ECB "
    "AAA curve, rolled monthly; a zero is more sensitive to rates than a coupon-bond index of "
    "the same maturity."
)


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    real: bool
    start: date | None
    end: date | None


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real"},
        optional={"start", "end"},
        where="[parameters]",
    )
    raw = parameters["blocks"]
    if not isinstance(raw, list) or not raw or not all(isinstance(b, str) for b in raw):
        raise ValidationError("blocks must be a non-empty list of building blocks")
    for name in raw:
        block(name)
    if len(set(raw)) != len(raw):
        raise ValidationError("blocks: a building block is listed twice")
    currency = text(parameters, "currency")
    if currency != NATIVE and (len(currency) != 3 or not currency.isupper()):
        raise ValidationError(f"currency must be an ISO code or {NATIVE!r}, got {currency!r}")
    real = boolean(parameters, "real")
    chosen = [block(b) for b in raw]
    in_euros = currency == "EUR" or (
        currency == NATIVE and all(b.currency == "EUR" for b in chosen)
    )
    if real and not in_euros:
        raise ValidationError('real terms use the euro-area HICP: set currency = "EUR"')
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(tuple(raw), currency, real, start, end)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(parameters.blocks, currency=parameters.currency, real=parameters.real)
    missing = sorted(_INPUT_OF[d] for d in needed if _INPUT_OF[d] not in given)
    if missing:
        raise ValidationError(f"[inputs] for asset_history: the chosen blocks need {missing}")


def _parser(dataset: str) -> Callable[[bytes, Provenance], Dataset]:
    if dataset in ("F-F_Research_Data_Factors", "Developed_3_Factors", "Europe_3_Factors",
                   "Emerging_5_Factors"):  # fmt: skip
        return lambda content, p: parse_ken_french(content, p, frequency=Frequency.MONTHLY)
    parsers: dict[str, Callable[[bytes, Provenance], Dataset]] = {
        FX_DATASET: parse_ecb_fx,
        "eonia": parse_eonia,
        "estr": parse_estr,
        "hicp_euro_area": lambda c, p: parse_hicp(c, p, publication_lag_days=_HICP_LAG_DAYS),
    }
    return parsers.get(dataset, parse_yield_curve)


def _load(path: Path, dataset: str) -> Dataset:
    if dataset.startswith(("F-F_", "Developed", "Europe", "Emerging")):
        provenance = ken_french_provenance(path, dataset)
    else:
        provenance = raw_provenance(path, source=ECB_SOURCE, dataset=dataset, terms=ECB_TERMS)
    return _parser(dataset)(path.read_bytes(), provenance)


def _summary(history: BlockHistory) -> pd.DataFrame:
    rows = {}
    for name in history.returns.columns:
        series = history.returns[name]
        growth = (1.0 + series).rolling(12).apply(lambda w: w.prod(), raw=True) - 1.0
        rows[name] = {
            "months": len(series),
            "annualised_return": annualised_geometric_return(series, periods_per_year=_PERIODS),
            "annualised_volatility": annualised_volatility(series, periods_per_year=_PERIODS),
            "max_drawdown": max_drawdown(series),
            "worst_12_months": float(growth.min()) if len(series) >= 12 else float("nan"),
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _coverage(history: BlockHistory) -> pd.DataFrame:
    rows = {
        b.id: {
            "name_en": b.name_en,
            "name_it": b.name_it,
            "asset_class": b.asset_class,
            "published_currency": b.currency,
            "construction": b.construction,
            "method": b.method,
            "sources": ", ".join(b.datasets),
            "first_month": f"{history.first[b.id]:%Y-%m}",
            "last_month": f"{history.last[b.id]:%Y-%m}",
        }
        for b in history.blocks
    }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    needed = needed_datasets(p.blocks, currency=p.currency, real=p.real)
    datasets = {d: _load(context.inputs[_INPUT_OF[d]], d) for d in needed}
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=p.real, start=p.start, end=p.end
    )
    returns = history.returns
    growth = (1.0 + returns).cumprod()
    notice = [_NOTICE]
    if any(b.construction == "model" for b in history.blocks):
        notice.append(_BOND_NOTICE)
    notice.append(ADVICE)
    tables = {
        "returns": Tagged(returns, "descriptive"),
        "growth": Tagged(growth, "descriptive"),
        "coverage": Tagged(_coverage(history), "descriptive"),
        "summary": Tagged(_summary(history), "descriptive"),
    }
    scalars = {
        "months": Tagged(float(len(returns)), "descriptive"),
        "first_month": Tagged(f"{returns.index[0]:%Y-%m}", "descriptive"),
        "last_month": Tagged(f"{returns.index[-1]:%Y-%m}", "descriptive"),
    }
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _file(name: str, dataset: str) -> InputSpec:
    return s.file(
        name,
        f"Source file of {dataset}, from the raw store (qrlab fetch) or downloaded by hand.",
        f"File sorgente di {dataset}, dall'archivio dei dati grezzi (qrlab fetch) o scaricato "
        "a mano.",
        required=False,
    )


SCHEMA = KindSchema(
    inputs=tuple(_file(name, dataset) for name, dataset in INPUTS.items()),
    parameters=(
        s.listing(
            "blocks",
            "The building blocks, in the order of the output columns.",
            "I blocchi, nell'ordine delle colonne dei risultati.",
            s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
        ),
        Field(
            "currency",
            FieldKind.CURRENCY,
            Help(
                'The currency of the returns (with ECB reference rates), or "native" to keep '
                "each block in its own.",
                'La valuta dei rendimenti (con i cambi di riferimento BCE), o "native" per '
                "lasciare ogni blocco nella sua.",
            ),
            also=(NATIVE,),
        ),
        s.boolean(
            "real",
            "Deflate with the euro-area HICP (returns in euros only).",
            "Deflaziona con l'HICP dell'area euro (solo rendimenti in euro).",
        ),
        s.day(
            "start",
            "Optional first month; absent: the first month all blocks share.",
            "Primo mese facoltativo; se assente, il primo mese comune a tutti i blocchi.",
            required=False,
        ),
        s.day(
            "end",
            "Optional last month; absent: the last month all blocks share.",
            "Ultimo mese facoltativo; se assente, l'ultimo mese comune a tutti i blocchi.",
            required=False,
        ),
    ),
)

KIND = ExperimentKind(
    name="asset_history",
    description="Monthly history of asset-class building blocks, in one currency, nominal or real",
    inputs=(),
    needs_seed=False,
    parameters=("blocks", "currency", "real"),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(INPUTS),
    optional_parameters=("start", "end"),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
