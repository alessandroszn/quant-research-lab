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
(``ecb_fx``), EONIA and €STR (``eonia``, ``estr``), the euro-area HICP (``hicp``), the AAA
spot curve (``yc_<n>y``) and the Bundesbank's German curve (``bund_<n>y``, 14.1b). A block is an
index proxy or a model, never a fund: the notice says so with every run.

**Annual JST blocks** (14.1c): with ``jst`` (the JST workbook, release 6), the blocks
``jst_<equity|bonds|bills>_<iso>`` give annual returns since 1870 in each country's own currency,
real terms with the country's own CPI. The tables are then in years: ``summary`` counts
``years`` and its *worst 12 months* is the worst year; the scalars are ``years``,
``first_year`` and ``last_year``; ``coverage`` adds the years JST interpolated.

**The owner's own series** (14.1b): ``[inputs.own_series]`` and ``[inputs.own_series_mapping]``
give, per key, a price file downloaded by hand and its price mapping, and
``[parameters.own_series.<key>]`` its column, names, asset class and whether its prices are
total returns. Each becomes a block for this run only, after the catalogue blocks.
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
    OWN_ASSET_CLASSES,
    BlockHistory,
    BuildingBlock,
    block,
    block_returns,
    check_own_key,
    needed_datasets,
    own_block,
    price_returns,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bundesbank import SOURCE as BUNDESBANK_SOURCE
from qrlab.data.bundesbank import TERMS as BUNDESBANK_TERMS
from qrlab.data.bundesbank import parse_bundesbank_curve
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
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.jst import SOURCE as JST_SOURCE
from qrlab.data.jst import TERMS as JST_TERMS
from qrlab.data.jst import parse_jst
from qrlab.data.ken_french import parse_ken_french
from qrlab.data.provenance import Dataset, Provenance
from qrlab.data.user_csv import PriceType, load_csv_mapping, parse_price_csv
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, local_provenance, text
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
    **{f"bund_{years}y": f"bund_spot_{years}y" for years in _CURVE},
    "jst": JST_DATASET,
}
"""Input name -> source dataset."""
_INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}
_GROUPS = ("own_series", "own_series_mapping")
_OWN_KEYS = {"column", "name_en", "name_it", "asset_class", "returns"}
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
_GERMAN_BOND_NOTICE = (
    "German government bond blocks are a model: a constant-maturity zero-coupon bond on the "
    "Bundesbank's curve of listed Federal securities, rolled from month end to month end, in "
    "Deutsche Mark before 1999; a zero is more sensitive to rates than a coupon-bond index of "
    "the same maturity."
)
_OWN_NOTICE = (
    "Own series are the owner's files, downloaded by hand: qrlab neither checks nor "
    "redistributes them."
)
_BUNDESBANK_NOTICE = "Source: Deutsche Bundesbank (German curve)."
_JST_NOTICE = (
    "JST blocks: Jorda-Schularick-Taylor Macrohistory Database, release 6, CC BY-NC-SA 4.0 "
    "(non-commercial; share only under the same licence); cite Jorda, Schularick and Taylor "
    "(2017) and Jorda, Knoll, Kuvshinov, Schularick and Taylor (2019). Annual nominal returns "
    "in each country's currency of the time; real terms use the same country's CPI."
)
_JST_FLAGS = ("eq_tr_interp", "eq_capgain_interp", "eq_dp_interp")


@dataclass(frozen=True)
class _Own:
    key: str
    column: str
    name_en: str
    name_it: str
    asset_class: str
    total: bool


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    real: bool
    start: date | None
    end: date | None
    own: tuple[_Own, ...] = ()


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real"},
        optional={"start", "end", "own_series"},
        where="[parameters]",
    )
    own = _parse_own(parameters)
    raw = parameters["blocks"]
    if not isinstance(raw, list) or not all(isinstance(b, str) for b in raw) or not (raw or own):
        raise ValidationError(
            "blocks must be a list of building blocks, non-empty unless own_series are given"
        )
    for name in raw:
        block(name)
    if len(set(raw)) != len(raw):
        raise ValidationError("blocks: a building block is listed twice")
    currency = text(parameters, "currency")
    if currency != NATIVE and (len(currency) != 3 or not currency.isupper()):
        raise ValidationError(f"currency must be an ISO code or {NATIVE!r}, got {currency!r}")
    real = boolean(parameters, "real")
    chosen = [block(b) for b in raw]
    annual = [b for b in chosen if b.frequency is Frequency.ANNUAL]
    if annual and (len(annual) != len(chosen) or own):
        raise ValidationError("annual JST blocks and monthly blocks cannot share a table")
    if annual and currency != NATIVE:
        raise ValidationError('annual JST blocks stay in their own currency: currency = "native"')
    hicp = [b for b in chosen if b.deflator is None]
    in_euros = currency == "EUR" or (
        currency == NATIVE and all(b.currency == "EUR" for b in hicp) and not own
    )
    if real and not in_euros:
        raise ValidationError('real terms use the euro-area HICP: set currency = "EUR"')
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(tuple(raw), currency, real, start, end, own)


def _parse_own(parameters: Mapping[str, object]) -> tuple[_Own, ...]:
    """Read ``[parameters.own_series.<key>]`` (absent: none)."""
    if "own_series" not in parameters:
        return ()
    value = parameters["own_series"]
    if not isinstance(value, dict) or not value:
        raise ValidationError("[parameters.own_series] must hold one table per own series")
    out = []
    for key, spec in value.items():
        where = f"[parameters.own_series.{key}]"
        check_own_key(key)
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        require_keys(spec, required=_OWN_KEYS, optional=set(), where=where)
        out.append(
            _Own(
                key=key,
                column=text(spec, "column"),
                name_en=text(spec, "name_en"),
                name_it=text(spec, "name_it"),
                asset_class=choice(spec, "asset_class", set(OWN_ASSET_CLASSES)),
                total=choice(spec, "returns", {"total", "price"}) == "total",
            )
        )
    return tuple(out)


def _missing_inputs(needed: list[str], given: frozenset[str] | set[str], who: str) -> None:
    missing = sorted(_INPUT_OF[d] for d in needed if _INPUT_OF[d] not in given)
    if missing:
        raise ValidationError(f"[inputs] for asset_history: {who} need {missing}")


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    # An own series' currency is known only from its mapping: whether it needs the FX rates is
    # checked when the run reads it (_missing_inputs).
    needed = needed_datasets(parameters.blocks, currency=parameters.currency, real=parameters.real)
    _missing_inputs(needed, given, "the chosen blocks")

    def keys(group: str) -> set[str]:
        return {n.split(".", 1)[1] for n in given if n.startswith(f"{group}.")}

    files, mappings = keys("own_series"), keys("own_series_mapping")
    specs = {o.key for o in parameters.own}
    if not files == mappings == specs:
        raise ValidationError(
            "own_series, own_series_mapping and [parameters.own_series] need the same keys: "
            f"got {[sorted(files), sorted(mappings), sorted(specs)]}"
        )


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
    elif dataset == JST_DATASET:
        provenance = raw_provenance(path, source=JST_SOURCE, dataset=dataset, terms=JST_TERMS)
        return parse_jst(path.read_bytes(), provenance)
    elif dataset.startswith("bund_spot_"):
        provenance = raw_provenance(
            path, source=BUNDESBANK_SOURCE, dataset=dataset, terms=BUNDESBANK_TERMS
        )
        return parse_bundesbank_curve(path.read_bytes(), provenance)
    else:
        provenance = raw_provenance(path, source=ECB_SOURCE, dataset=dataset, terms=ECB_TERMS)
    return _parser(dataset)(path.read_bytes(), provenance)


def _summary(history: BlockHistory) -> pd.DataFrame:
    annual = history.frequency is Frequency.ANNUAL
    periods = 1 if annual else _PERIODS
    rows = {}
    for name in history.returns.columns:
        series = history.returns[name]
        if annual:  # 12 months are one year
            worst = float(series.min())
        else:
            growth = (1.0 + series).rolling(12).apply(lambda w: w.prod(), raw=True) - 1.0
            worst = float(growth.min()) if len(series) >= 12 else float("nan")
        rows[name] = {
            "years" if annual else "months": len(series),
            "annualised_return": annualised_geometric_return(series, periods_per_year=periods),
            "annualised_volatility": annualised_volatility(series, periods_per_year=periods),
            "max_drawdown": max_drawdown(series),
            "worst_12_months": worst,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _coverage(history: BlockHistory, interpolated: Mapping[str, list[int]]) -> pd.DataFrame:
    annual = history.frequency is Frequency.ANNUAL
    unit, label = ("year", "%Y") if annual else ("month", "%Y-%m")
    rows: dict[str, dict[str, object]] = {}
    for b in history.blocks:
        rows[b.id] = {
            "name_en": b.name_en,
            "name_it": b.name_it,
            "asset_class": b.asset_class,
            "published_currency": b.currency,
            "construction": b.construction,
            "method": b.method,
            "sources": ", ".join(b.datasets) or "the owner's file",
            f"first_{unit}": f"{history.first[b.id]:{label}}",
            f"last_{unit}": f"{history.last[b.id]:{label}}",
        }
        if annual:
            years = interpolated.get(b.id, [])
            rows[b.id]["interpolated_years"] = " ".join(str(y) for y in years) or "none"
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _interpolated(history: BlockHistory, datasets: Mapping[str, Dataset]) -> dict[str, list[int]]:
    """Per JST equity block, the years in the window that JST flags as interpolated."""
    if JST_DATASET not in datasets:
        return {}
    status = datasets[JST_DATASET].status
    assert status is not None  # parse_jst always records it
    window = status.loc[history.returns.index[0] : history.returns.index[-1]]
    out = {}
    for b in history.blocks:
        if b.id.startswith("jst_equity_"):
            iso = b.id.rsplit("_", 1)[1].upper()
            flags = {f"{iso}.{flag}" for flag in _JST_FLAGS}
            out[b.id] = [
                day.year
                for day, text in zip(pd.DatetimeIndex(window.index), window, strict=True)
                if flags & set(str(text).split())
            ]
    return out


def _own_blocks(
    context: RunContext, own: tuple[_Own, ...]
) -> tuple[list[BuildingBlock], list[str]]:
    """Build each own series' block; return them and the notes on cut months."""
    files, mappings = context.group("own_series"), context.group("own_series_mapping")
    blocks, notes = [], []
    for spec in own:
        path = files[spec.key]
        provenance = local_provenance(path, dataset=f"own_series_{spec.key}")
        data = parse_price_csv(path.read_bytes(), provenance, load_csv_mapping(mappings[spec.key]))
        if spec.column not in data.dataset.data.columns:
            raise ValidationError(
                f"own series {spec.key}: column {spec.column!r} is not in the mapping's "
                f"{sorted(data.dataset.data.columns)}"
            )
        price_type = data.price_types[spec.column]
        if price_type is PriceType.TOTAL_RETURN and not spec.total:
            raise ValidationError(
                f'own series {spec.key}: the mapping says total return, so returns = "total"'
            )
        prices = data.dataset.data[spec.column].rename(spec.key)
        returns, cut = price_returns(prices)
        if cut:
            notes.append(f"{spec.key}: the file's last month is incomplete and left out.")
        kind = "total" if spec.total else "price"
        method = (
            f"The owner's file {path.name}: month-end {kind} returns of {spec.column} "
            f"({price_type.value} in the mapping)"
        )
        currency = data.dataset.currency
        assert currency is not None  # a price mapping always declares its currency
        blocks.append(
            own_block(
                spec.key,
                returns,
                name_en=spec.name_en,
                name_it=spec.name_it,
                asset_class=spec.asset_class,
                currency=currency.code,
                method=method,
            )
        )
    return blocks, notes


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    own, cut_notes = _own_blocks(context, p.own)
    needed = needed_datasets(p.blocks, currency=p.currency, real=p.real, own=own)
    if own:
        currencies = sorted({b.currency for b in own})
        _missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})")
    datasets = {d: _load(context.inputs[_INPUT_OF[d]], d) for d in needed}
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=p.real, start=p.start, end=p.end, own=own
    )
    returns = history.returns
    growth = (1.0 + returns).cumprod()
    notice = [_NOTICE]
    if any(b.id.startswith("euro_gov_") for b in history.blocks):
        notice.append(_BOND_NOTICE)
    if any(b.id.startswith("german_gov_") for b in history.blocks):
        notice.extend((_GERMAN_BOND_NOTICE, _BUNDESBANK_NOTICE))
    interpolated = _interpolated(history, datasets)
    if JST_DATASET in datasets:
        notice.append(_JST_NOTICE)
        notice.extend(
            f"{name}: years interpolated by JST in the window: {' '.join(map(str, years))}."
            for name, years in interpolated.items()
            if years
        )
    if own:
        notice.append(_OWN_NOTICE)
        notice.extend(cut_notes)
    notice.append(ADVICE)
    tables = {
        "returns": Tagged(returns, "descriptive"),
        "growth": Tagged(growth, "descriptive"),
        "coverage": Tagged(_coverage(history, interpolated), "descriptive"),
        "summary": Tagged(_summary(history), "descriptive"),
    }
    unit, label = ("year", "%Y") if history.frequency is Frequency.ANNUAL else ("month", "%Y-%m")
    scalars = {
        f"{unit}s": Tagged(float(len(returns)), "descriptive"),
        f"first_{unit}": Tagged(f"{returns.index[0]:{label}}", "descriptive"),
        f"last_{unit}": Tagged(f"{returns.index[-1]:{label}}", "descriptive"),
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
    inputs=(
        *(_file(name, dataset) for name, dataset in INPUTS.items()),
        s.group(
            "own_series",
            "Your own price files (CSV or xlsx) downloaded by hand, one per key: each becomes "
            "a block.",
            "I tuoi file prezzi (CSV o xlsx) scaricati a mano, uno per chiave: ognuno diventa "
            "un blocco.",
        ),
        s.group(
            "own_series_mapping",
            "The price mapping (TOML) of each own series, with the same keys.",
            "La mappatura dei prezzi (TOML) di ogni serie tua, con le stesse chiavi.",
        ),
    ),
    parameters=(
        s.listing(
            "blocks",
            "The building blocks, in the order of the output columns (may be empty with own "
            "series).",
            "I blocchi, nell'ordine delle colonne dei risultati (può essere vuoto con serie tue).",
            s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
            allow_empty=True,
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
        s.mapping(
            "own_series",
            "Per own series key: its column, names, asset class and kind of returns.",
            "Per chiave di serie tua: colonna, nomi, classe di attivo e tipo di rendimenti.",
            FieldKind.TEXT,
            s.table(
                "series",
                "One own series.",
                "Una serie tua.",
                (
                    s.text(
                        "column",
                        "The instrument column of the mapping to use.",
                        "La colonna (strumento) della mappatura da usare.",
                    ),
                    s.text("name_en", "Name in English.", "Nome in inglese."),
                    s.text("name_it", "Name in Italian.", "Nome in italiano."),
                    s.choice(
                        "asset_class",
                        "The asset class it stands for.",
                        "La classe di attivo che rappresenta.",
                        OWN_ASSET_CLASSES,
                    ),
                    s.choice(
                        "returns",
                        '"total" if the prices include reinvested income (an accumulating '
                        'fund, gold), else "price".',
                        '"total" se i prezzi includono i proventi reinvestiti (un fondo ad '
                        'accumulazione, l\'oro), altrimenti "price".',
                        ("price", "total"),
                    ),
                ),
            ),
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
    optional_parameters=("start", "end", "own_series"),
    input_groups=_GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
