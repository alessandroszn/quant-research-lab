"""Interest-rate swaps as an overlay in ``shock_lab`` (step 22.8): settings, curves and tables.

``[[parameters.swaps]]`` adds plain payer or receiver swaps to the candidates, each on a stated
share of the candidate's value and valued on one stored zero curve on one day
(:mod:`qrlab.derivatives.swaps`, :mod:`qrlab.blocks.curves`, design note
``docs/design/22.8-swaps-and-hedging.md``). A shock's ``rates_bp`` moves the whole curve in
parallel and the swap is revalued in full; no other rule touches it. A swap struck off the
market has a value on the day: it is reported in ``swaps``, not counted as a return.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.blocks import CURVES, CurveRates, curve_datasets, curve_rates
from qrlab.core.errors import ValidationError
from qrlab.data.eiopa import SOURCE as EIOPA_SOURCE
from qrlab.data.eiopa import TERMS as EIOPA_TERMS
from qrlab.data.eiopa import parse_eiopa_curve
from qrlab.data.provenance import Dataset
from qrlab.derivatives import (
    PAYMENTS_PER_YEAR,
    Swap,
    SwapSide,
    ZeroCurve,
    annuity,
    dv01,
    par_rate,
    swap_value,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import day, number, text, whole
from qrlab.experiments.kinds._studies import raw_provenance
from qrlab.experiments.registry import RunContext
from qrlab.experiments.schema import Field, InputSpec

__all__ = [
    "CHECK_MATURITIES",
    "CURVE_INPUTS",
    "EIOPA_INPUT",
    "FIELD",
    "KEY",
    "NOTICE",
    "Priced",
    "SwapSpec",
    "check_inputs",
    "curve_check",
    "input_of",
    "input_specs",
    "loose_datasets",
    "move",
    "needed_datasets",
    "parse_swaps",
    "price",
    "source_of",
    "swap_table",
]

KEY = "swaps"
EIOPA_INPUT = "eiopa_curve"
"""The input of EIOPA's file for the swaps' day (one file per month end)."""
CURVE_INPUTS: Mapping[str, str] = {
    **{f"yc_{y}y": f"yc_aaa_spot_{y}y" for y in range(1, 31)},
    **{f"bund_{y}y": f"bund_spot_{y}y" for y in range(1, 31)},
    "us_curve": b.INPUTS["us_curve"],
    "uk_curve": b.INPUTS["uk_curve"],
}
"""Input name -> dataset of every government curve; names shared with the blocks' inputs."""
_DATASET_INPUT = {dataset: name for name, dataset in CURVE_INPUTS.items()}
CHECK_MATURITIES = (2, 5, 10, 20)
"""The maturities of ``curve_check``: EIOPA's par rates against the ECB AAA curve's."""
NOTICE = (
    "Swaps are plain fixed-for-floating swaps valued on one zero curve, linear in the "
    "continuously compounded rate between whole years and flat below one year, with one curve "
    "for discounting and the floating rate; payments fall on exact fractions of a year. On a "
    "government curve the swap spread is missing: no free history of market swap rates was "
    "found, and EIOPA's curve, built from swaps, carries its own credit-risk adjustment (and "
    "past 20 years its extrapolation). Only rates_bp moves a swap: the whole curve in parallel, "
    "the swap revalued in full. A value is a model's, not a price."
)


@dataclass(frozen=True)
class SwapSpec:
    """One swap as given: its curve and day, its terms and the candidates that hold it."""

    name: str
    curve: str
    as_of: date | None
    maturity: int
    side: SwapSide
    notional: float
    fixed_rate: float | None
    payments_per_year: int
    candidates: tuple[str, ...]


def _one(value: object, where: str, candidates: Sequence[str]) -> SwapSpec:
    if not isinstance(value, dict):
        raise ValidationError(f"{where} must be a table")
    require_keys(
        value,
        required={"name", "curve", "maturity", "side", "notional"},
        optional={"as_of", "fixed_rate", "payments_per_year", "candidates"},
        where=where,
    )
    curve = text(value, "curve")
    if curve not in CURVES:
        raise ValidationError(f"{where}.curve must be one of {sorted(CURVES)}, got {curve!r}")
    as_of = day(value, "as_of") if "as_of" in value else None
    if CURVES[curve].dated and as_of is None:
        raise ValidationError(f"{where}: the {curve} curve needs as_of (one file per month end)")
    maturity = whole(value, "maturity", minimum=1)
    if maturity > 30:
        raise ValidationError(f"{where}.maturity must be 1 to 30 years, got {maturity}")
    side = text(value, "side")
    if side not in ("payer", "receiver"):
        raise ValidationError(f'{where}.side must be "payer" or "receiver", got {side!r}')
    notional = number(value, "notional")
    if not notional > 0:
        raise ValidationError(f"{where}.notional must be a share of the value above 0")
    per_year = whole(value, "payments_per_year", minimum=1) if "payments_per_year" in value else 1
    if per_year not in PAYMENTS_PER_YEAR:
        raise ValidationError(f"{where}.payments_per_year must be one of {PAYMENTS_PER_YEAR}")
    held = value.get("candidates", list(candidates))
    if not isinstance(held, list) or not held or not all(isinstance(c, str) for c in held):
        raise ValidationError(f"{where}.candidates must be a non-empty list of candidates")
    if unknown := sorted(set(held) - set(candidates)):
        raise ValidationError(f"{where}.candidates: no candidate {unknown}")
    fixed = number(value, "fixed_rate") if "fixed_rate" in value else None
    return SwapSpec(text(value, "name"), curve, as_of, maturity, side,  # type: ignore[arg-type]
                    notional, fixed, per_year, tuple(held))  # fmt: skip


def parse_swaps(
    parameters: Mapping[str, object], *, currency: str, candidates: Sequence[str],
    taken: set[str],
) -> tuple[SwapSpec, ...]:  # fmt: skip
    """Return the swaps, none without a swaps list.

    Each swap's curve must be in the portfolio's currency, its name new among the blocks and
    own series, and the swaps on EIOPA's curve must share one day (one input file).
    """
    if KEY not in parameters:
        return ()
    raw = parameters[KEY]
    if not isinstance(raw, list) or not raw:
        raise ValidationError("swaps must be a non-empty list of tables ([[parameters.swaps]])")
    out = tuple(_one(v, f"swaps[{i}]", candidates) for i, v in enumerate(raw))
    names = [spec.name for spec in out]
    if len(set(names)) != len(names):
        raise ValidationError("swaps: two swaps share a name")
    if clash := sorted(set(names) & taken):
        raise ValidationError(f"swaps: {clash} are named like a block or an own series")
    for spec in out:
        code = CURVES[spec.curve].currency
        if code != currency:
            raise ValidationError(
                f"swap {spec.name}: the {spec.curve} curve is in {code} and the portfolio in "
                f"{currency}; hedging a swap is not modelled"
            )
    days = {spec.as_of for spec in out if CURVES[spec.curve].dated}
    if len(days) > 1:
        raise ValidationError("swaps on eiopa_euro must share one as_of: one input file")
    return out


def _datasets(specs: Sequence[SwapSpec], *, checked: bool) -> list[str]:
    names: set[str] = set()
    for spec in specs:
        names.update(curve_datasets(spec.curve, spec.as_of))
        if checked and CURVES[spec.curve].dated:  # curve_check reads the ECB curve that day
            names.update(curve_datasets("euro_aaa", spec.as_of))
    return sorted(names)


def needed_datasets(specs: Sequence[SwapSpec]) -> list[str]:
    """Return the datasets the swaps' curves need, and the ECB curve for ``curve_check``."""
    return _datasets(specs, checked=True)


def input_of(dataset: str) -> str:
    """Return the input name a curve's dataset is given under."""
    return EIOPA_INPUT if dataset.startswith("EIOPA_RFR_") else _DATASET_INPUT[dataset]


def source_of(dataset: str) -> str:
    """Return the raw-store folder of a curve's dataset."""
    return EIOPA_SOURCE if dataset.startswith("EIOPA_RFR_") else b.source_of(dataset)


def loose_datasets(raw: object) -> list[str]:
    """Return the curves' datasets of a swaps list as typed, before it is checked (the app)."""
    if not isinstance(raw, list):
        return []
    names: set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping) or item.get("curve") not in CURVES:
            continue
        curve = str(item["curve"])
        when = item.get("as_of")
        when = when if isinstance(when, date) else None
        try:
            names.update(curve_datasets(curve, when))
            if CURVES[curve].dated:
                names.update(curve_datasets("euro_aaa", when))
        except ValidationError:  # EIOPA without its day: the kind says so
            continue
    return sorted(names)


def check_inputs(specs: Sequence[SwapSpec], given: frozenset[str], kind: str) -> None:
    """Refuse swaps whose curves have no input among ``given``."""
    missing = sorted({input_of(d) for d in needed_datasets(specs)} - set(given))
    if missing:
        raise ValidationError(f"[inputs] for {kind}: the swaps' curves need {missing}")


def _load(context: RunContext, dataset: str) -> Dataset:
    path = context.inputs[input_of(dataset)]
    if dataset.startswith("EIOPA_RFR_"):
        provenance = raw_provenance(path, source=EIOPA_SOURCE, dataset=dataset, terms=EIOPA_TERMS)
        return parse_eiopa_curve(path.read_bytes(), provenance)
    return b.load(path, dataset)


@dataclass(frozen=True)
class Priced:
    """A swap on its curve's day: the swap, the curve and what it is worth."""

    spec: SwapSpec
    rates: CurveRates
    zero: ZeroCurve
    swap: Swap
    par: float
    annuity: float
    value: float
    dv01: float


def price(context: RunContext, specs: Sequence[SwapSpec]) -> tuple[Priced, ...]:
    """Read each swap's curve and value the swap on it (a missing fixed rate: the par rate)."""
    datasets = {d: _load(context, d) for d in needed_datasets(specs)}
    out = []
    for spec in specs:
        rates = curve_rates(spec.curve, datasets, spec.as_of)
        zero = ZeroCurve(rates.maturities, rates.rates, below_first="flat")
        par = par_rate(zero, spec.maturity, spec.payments_per_year)
        fixed = par if spec.fixed_rate is None else spec.fixed_rate
        swap = Swap(spec.maturity, fixed, spec.payments_per_year, spec.side, spec.notional)
        out.append(Priced(spec, rates, zero, swap, par,
                          annuity(zero, spec.maturity, spec.payments_per_year),
                          swap_value(swap, zero), dv01(swap, zero)))  # fmt: skip
    return tuple(out)


def move(priced: Priced, rates_bp: float) -> float:
    """Return the change in the swap's value, a share of the candidate's, after a parallel move."""
    shifted = priced.zero.shifted(rates_bp / 10_000)
    return swap_value(priced.swap, shifted) - priced.value


def swap_table(priced: Sequence[Priced]) -> pd.DataFrame:
    """Return each swap's terms, curve, day and value, as shares of the candidate's value."""
    rows = [
        {
            "swap": p.spec.name, "curve": p.spec.curve, "day": p.rates.day.isoformat(),
            "side": p.spec.side, "maturity": p.spec.maturity,
            "payments_per_year": p.spec.payments_per_year, "notional": p.spec.notional,
            "par_rate": p.par, "fixed_rate": p.swap.fixed_rate, "annuity": p.annuity,
            "value": p.value, "dv01_per_10000": p.dv01 / p.spec.notional * 10_000,
            "candidates": ", ".join(p.spec.candidates),
        }
        for p in priced
    ]  # fmt: skip
    return pd.DataFrame(rows).set_index("swap")


def curve_check(context: RunContext, priced: Sequence[Priced]) -> pd.DataFrame | None:
    """Return EIOPA's par rates against the ECB AAA curve's on the same day, or ``None``."""
    dated = [p for p in priced if CURVES[p.spec.curve].dated]
    if not dated:
        return None
    eiopa = dated[0].zero
    when = dated[0].spec.as_of
    names = curve_datasets("euro_aaa", when)
    ecb_rates = curve_rates("euro_aaa", {d: _load(context, d) for d in names}, when)
    ecb = ZeroCurve(ecb_rates.maturities, ecb_rates.rates, below_first="flat")
    rows = []
    for years in CHECK_MATURITIES:
        a, e = par_rate(eiopa, years, 1), par_rate(ecb, years, 1)
        rows.append({
            "maturity": years, "eiopa_day": dated[0].rates.day.isoformat(),
            "ecb_day": ecb_rates.day.isoformat(), "eiopa_par_rate": a, "ecb_aaa_par_rate": e,
            "difference": a - e,
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("maturity")


def input_specs(taken: set[str]) -> tuple[InputSpec, ...]:
    """Return the curve files the blocks' inputs do not already list, and EIOPA's."""
    extra = [
        s.file(name, f"Source file of {dataset}, for the swaps' curve.",
               f"File sorgente di {dataset}, per la curva degli swap.", required=False)
        for name, dataset in CURVE_INPUTS.items()
        if name not in taken
    ]  # fmt: skip
    extra.append(
        s.file(
            EIOPA_INPUT,
            "EIOPA's ZIP of the swaps' month end (EIOPA_RFR_<YYYYMMDD>.zip), downloaded by hand.",
            "Lo ZIP di EIOPA della fine del mese degli swap (EIOPA_RFR_<AAAAMMGG>.zip), "
            "scaricato a mano.",
            required=False,
        )
    )
    return tuple(extra)


def _swap_fields() -> tuple[Field, ...]:
    return (
        s.text("name", "The swap's name in the tables.", "Il nome dello swap nelle tabelle."),
        s.choice(
            "curve",
            "The zero curve it is valued on.",
            "La curva a zero su cui è valutato.",
            tuple(CURVES),
        ),
        s.day(
            "as_of",
            "The curve's day; absent: its last day (needed for eiopa_euro).",
            "Il giorno della curva; se assente: l'ultimo (necessario per eiopa_euro).",
            required=False,
        ),
        s.integer("maturity", "Years, 1 to 30.", "Anni, da 1 a 30.", minimum=1, maximum=30),
        s.choice(
            "side",
            "payer pays the fixed rate, receiver receives it.",
            "payer paga il tasso fisso, receiver lo riceve.",
            ("payer", "receiver"),
        ),
        s.number(
            "notional",
            "A share of the candidate's value.",
            "Una quota del valore del candidato.",
            minimum=0.0,
            open_minimum=True,
            unit="fraction",
        ),
        s.number(
            "fixed_rate",
            "A year; absent: the par rate on the day.",
            "All'anno; se assente: il tasso swap equo del giorno.",
            unit="fraction",
            required=False,
        ),
        s.integer(
            "payments_per_year",
            "Fixed payments a year: 1, 2, 4 or 12; absent: 1.",
            "Pagamenti fissi all'anno: 1, 2, 4 o 12; se assente: 1.",
            minimum=1,
            maximum=12,
            required=False,
        ),
        s.listing(
            "candidates",
            "The candidates that hold it; absent: all of them.",
            "I candidati che lo detengono; se assente: tutti.",
            s.text("candidate", "A candidate.", "Un candidato."),
            required=False,
        ),
    )


FIELD = s.records(
    KEY,
    "Optional: interest-rate swaps added to the candidates, moved by rates_bp.",
    "Facoltativo: swap su tassi d'interesse aggiunti ai candidati, mossi da rates_bp.",
    _swap_fields(),
    required=False,
)
