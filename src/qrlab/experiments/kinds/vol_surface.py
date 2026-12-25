r"""Experiment kind ``vol_surface``: a volatility surface, its arbitrage and local volatility.

The kind of design note 17.5, step 17.5c (``docs/design/17.5-volatility-surfaces.md``). From
quotes on a valuation date it fits an implied-volatility surface (raw SVI per expiry, or SSVI),
checks it for static arbitrage, derives Dupire's local volatility and values contracts under
it (:mod:`qrlab.derivatives.surface`, :mod:`qrlab.derivatives.local_volatility`).

**The quotes** are synthetic (``source = "synthetic"``: a stated SSVI surface, Black-76 prices,
a seeded noise and a bid-ask spread, labelled so everywhere) or a CSV file the owner imports
(``source = "file"``, the input ``quotes``, kept in the git-ignored ``data/`` folder; a file
elsewhere is refused). For each expiry:

- quotes are refused with their reason: expired, no bid, an ask below the bid, a mid outside
  its no-arbitrage bounds, or no forward;
- the discount factor and the forward come from put-call parity, over the
  :data:`PARITY_STRIKES` strikes nearest the money, or, where fewer than two strikes have a
  call and a put, from the stated ``rate`` and ``dividend_yield``, and the run says which;
- the out-of-the-money option at each strike enters the fit, at its mid, with its implied
  volatility by Black-76 on that forward; an expiry with fewer than five such quotes is left
  out, since SVI has five parameters.

It writes:

- ``quotes``: every quote, its forward, log-moneyness, the bid's, mid's and ask's implied
  volatilities, and whether it entered the fit, or why not;
- ``forwards``: the discount factor and the forward per expiry, their source and residuals;
- ``fit``: the parameters per expiry and the errors in volatility points;
- ``checks``: the butterfly and calendar checks on a stated grid, whether a violation lies
  inside the quoted strikes, and on synthetic quotes the forwards against the true ones;
- ``surface`` and ``local_volatility``: both on a grid of log-moneyness and time. A point
  where local volatility is not defined shows the reason, not a number;
- ``round_trip``: each fitted quote valued under local volatility on the grid and by
  Monte Carlo, the implied volatility recovered from each, and its difference from the
  surface;
- ``prices``, if contracts are given: each under local volatility, beside Black-Scholes at
  the at-the-money volatility and at the strike's own.

**Heston on the same quotes** (17.6c, ``docs/design/17.6-heston.md``): with
``[parameters.heston]`` (``starts``, ``redraws``, ``paths``, ``steps``), Heston's model is
calibrated to the quotes the surface fits (:func:`qrlab.derivatives.calibrate_heston`), and
the run also writes:

- ``heston``: the best fit's parameters, its Feller gap, its errors in volatility points, the
  share of quotes it fits inside their spread, and the condition number of :math:`J^\top J`;
- ``heston_fit``: each quote against the model's implied volatility;
- ``heston_stability``: every start's end point and error, each redraw's fit, and the 5th,
  50th and 95th percentiles of each parameter over the quotes redrawn uniformly within their
  bid-ask volatilities, each set with its seed ``[seed, 2, r]``, recalibrated from the best fit;
- in ``prices``, each contract under Heston beside local volatility: a vanilla by COS, a
  barrier on paths (QE with the martingale correction and the Brownian bridge, seed
  ``[seed, 3, i]``, the same in every redraw), the redraws' percentiles of the value, and the
  gap between the two models.

**Stochastic local volatility** (21.6, ``docs/design/21.6-stochastic-local-volatility.md``): with
``[parameters.stochastic_local]`` (``mixing``, ``particles``, ``paths``, ``steps_per_year``,
``steps_between_expiries``, ``largest_error``), Heston's best fit, its volatility of variance
times each mixing weight, is multiplied by a leverage function that makes it reprice the surface
(:mod:`qrlab.derivatives.stochastic_local`). The run also writes:

- ``mixing_prices``: each contract at each weight, beside the two pure models, with the paths'
  standard error, the bias by halving the steps, and the weight's largest repricing error. Above
  ``largest_error`` volatility points, two standard errors included, the weight gives no value and
  its rows say why;
- ``repricing``: that check, on the surface's own options at every expiry up to the last
  contract's, from -2 to +2 standard deviations;
- ``leverage``: the leverage function on the surface's grid, where the particles are.

The particles' seed is ``[seed, 4]`` and the paths' ``[seed, 5]``, the same for every weight.

A surface with arbitrage does not stop the run: local volatility, the round trip and the
prices are refused where it is not defined, row by row, with the reason. Every table is tagged
``descriptive``: a fit and a model evaluated on stated inputs, not an estimate tested out of
sample.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MIN_PATHS,
    Barrier,
    BarrierKind,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    HestonQuotes,
    LeverageOption,
    LocalVolatility,
    Market,
    OptionContract,
    OptionType,
    SsviParameters,
    SviSlice,
    VolSurface,
    barrier_value,
    black76_implied_volatility,
    bsm_value,
    calibrate_heston,
    check_surface,
    fit_ssvi,
    fit_svi,
    heston_cos,
    heston_monte_carlo,
    heston_starts,
    local_vol_grid,
    local_vol_monte_carlo,
    parity_forward,
    synthetic_quotes,
    year_fraction,
)
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _stochastic_local as mixing
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema

__all__ = ["CHECK_GRID", "KIND", "PARITY_STRIKES", "SCHEMA", "SURFACE_GRID"]

Array = NDArray[np.float64]

_NAME = "vol_surface"
_DAY_COUNTS = {d.value: d for d in DayCount}
_KEY = re.compile(r"[a-z][a-z0-9_]*")
_FITS = {"svi", "ssvi"}
_MIN_QUOTES = 5
PARITY_STRIKES = 6
"""Strikes nearest the money in each expiry's parity line."""
CHECK_GRID = np.linspace(-3.0, 3.0, 6001)
"""Log-moneyness of the arbitrage checks."""
SURFACE_GRID = np.round(np.linspace(-1.0, 1.0, 41), 10)
"""Log-moneyness of the ``surface`` and ``local_volatility`` tables."""
_FORWARD_TOLERANCE = 1e-10
_COLUMNS = ("expiry", "strike", "type", "bid", "ask")

_SYNTHETIC_NOTICE = (
    "SYNTHETIC QUOTES: made from a stated SSVI surface with a seeded noise and a bid-ask "
    "spread, not market data."
)
_FILE_NOTICE = (
    "Imported quotes from a local file; its hash is in the run record. Runs on them stay local."
)
_LOCAL_NOTICE = (
    "Local volatility is Dupire's, from the fitted surface's exact derivatives: the one "
    "diffusion that reprices every vanilla option on it. A model value is not a market quote."
)


@dataclass(frozen=True)
class _Synthetic:
    rate: float
    dividend_yield: float
    expiries: tuple[date, ...]
    atm_volatility: tuple[float, ...]
    parameters: SsviParameters
    moneyness: tuple[float, ...]
    noise: float
    spread: float


@dataclass(frozen=True)
class _File:
    rate: float | None
    dividend_yield: float | None


@dataclass(frozen=True)
class _Settings:
    spot_steps: int
    time_steps: int
    paths: int
    steps: int


@dataclass(frozen=True)
class _HestonSettings:
    starts: int
    redraws: int
    paths: int
    steps: int


@dataclass(frozen=True)
class _Contract:
    name: str
    option_type: OptionType
    strike: float
    expiry: date
    barrier: tuple[BarrierKind, float] | None


@dataclass(frozen=True)
class _Parameters:
    underlying: str
    currency: str
    valuation_date: date
    spot: float
    day_count: DayCount
    fit: str
    quotes: _Synthetic | _File
    settings: _Settings
    contracts: tuple[_Contract, ...]
    heston: _HestonSettings | None = None  # 17.6c
    stochastic_local: mixing.Settings | None = None  # 21.6


# --- parsing ----------------------------------------------------------------------------------


def _numbers(parent: Mapping[str, object], key: str) -> tuple[float, ...]:
    value = parent[key]
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{key} must be a non-empty list of numbers")
    out = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(float(item)):
            raise ValidationError(f"{key} must be a non-empty list of numbers")
        out.append(float(item))
    return tuple(out)


def _dates(parent: Mapping[str, object], key: str) -> tuple[date, ...]:
    value = parent[key]
    if not isinstance(value, list) or not value or not all(isinstance(v, date) for v in value):
        raise ValidationError(f"{key} must be a non-empty list of dates")
    return tuple(value)


def _quotes(value: Mapping[str, object], valuation: date) -> _Synthetic | _File:
    source = choice(value, "source", {"synthetic", "file"})
    if source == "file":
        table({"quotes": value}, "quotes", required={"source"},
              optional={"rate", "dividend_yield"})  # fmt: skip
        has = {"rate" in value, "dividend_yield" in value}
        if has == {True, False}:
            raise ValidationError("quotes: give rate and dividend_yield together, or neither")
        if "rate" in value:
            return _File(number(value, "rate"), number(value, "dividend_yield"))
        return _File(None, None)
    keys = {"source", "rate", "dividend_yield", "expiries", "atm_volatility", "rho", "eta",
            "gamma", "moneyness", "noise", "spread"}  # fmt: skip
    table({"quotes": value}, "quotes", required=keys, optional=set())
    expiries = _dates(value, "expiries")
    if any(b <= a for a, b in itertools.pairwise(expiries)):
        raise ValidationError("quotes: expiries must be increasing, none twice")
    if expiries[0] <= valuation:
        raise ValidationError("quotes: every expiry must be after the valuation date")
    vols = _numbers(value, "atm_volatility")
    if len(vols) != len(expiries):
        raise ValidationError("quotes: one atm_volatility per expiry")
    moneyness = _numbers(value, "moneyness")
    if len(moneyness) < _MIN_QUOTES or len(set(moneyness)) != len(moneyness):
        raise ValidationError(
            f"quotes: moneyness needs at least {_MIN_QUOTES} distinct points (SVI has five "
            "parameters)"
        )
    try:
        parameters = SsviParameters(rho=number(value, "rho"), eta=number(value, "eta"),
                                    gamma=number(value, "gamma"))  # fmt: skip
    except ValidationError as exc:
        raise ValidationError(f"quotes: {exc}") from None
    noise, spread = number(value, "noise"), number(value, "spread")
    if noise < 0 or spread < 0:
        raise ValidationError("quotes: noise and spread must not be negative")
    return _Synthetic(number(value, "rate"), number(value, "dividend_yield"), expiries, vols,
                      parameters, tuple(sorted(moneyness)), noise, spread)  # fmt: skip


def _contracts(value: object, valuation: date) -> tuple[_Contract, ...]:
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ValidationError("contracts must be a list of tables")
    out, names = [], set()
    for item in value:
        table({"contract": item}, "contract", required={"name", "type", "strike", "expiry"},
              optional={"barrier"})  # fmt: skip
        name = text(item, "name")
        if not _KEY.fullmatch(name):
            raise ValidationError(
                f"contract name {name!r}: lower-case letters, digits and underscores, starting "
                "with a letter"
            )
        if name in names:
            raise ValidationError(f"contract name {name!r} is given twice")
        names.add(name)
        strike = number(item, "strike")
        if strike <= 0:
            raise ValidationError(f"contract {name}: strike must be above zero")
        expiry = day(item, "expiry")
        if expiry <= valuation:
            raise ValidationError(f"contract {name}: the expiry must be after the valuation date")
        barrier = None
        if "barrier" in item:
            spec = table(item, "barrier", required={"type", "level"}, optional=set())
            level = number(spec, "level")
            if level <= 0:
                raise ValidationError(f"contract {name}: the barrier level must be above zero")
            kind = BarrierKind(choice(spec, "type", {k.value for k in BarrierKind}))
            barrier = (kind, level)
        option_type = OptionType(choice(item, "type", {"call", "put"}))
        out.append(_Contract(name, option_type, strike, expiry, barrier))
    return tuple(out)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    valuation = day(parameters, "valuation_date")
    spot = number(parameters, "spot")
    if spot <= 0:
        raise ValidationError("spot must be above zero")
    quotes = parameters["quotes"]
    if not isinstance(quotes, dict):
        raise ValidationError("quotes must be a table with a source")
    grid = table(
        parameters,
        "local_volatility",
        required={"spot_steps", "time_steps", "paths", "steps"},
        optional=set(),
    )
    settings = _Settings(
        whole(grid, "spot_steps", minimum=4),
        whole(grid, "time_steps", minimum=2),
        whole(grid, "paths", minimum=100),
        whole(grid, "steps", minimum=2),
    )
    if settings.steps % 2 or settings.paths % 2:
        raise ValidationError("local_volatility: paths and steps must be even")
    contracts = _contracts(parameters.get("contracts", []), valuation)
    return _Parameters(
        underlying=text(parameters, "underlying"),
        currency=text(parameters, "currency"),
        valuation_date=valuation,
        spot=spot,
        day_count=_DAY_COUNTS[choice(parameters, "day_count", set(_DAY_COUNTS))],
        fit=choice(parameters, "fit", _FITS),
        quotes=_quotes(quotes, valuation),
        settings=settings,
        contracts=contracts,
        heston=_heston_settings(parameters),
        stochastic_local=mixing.parse(parameters),
    )


def _check_inputs(parameters: object, names: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    if isinstance(parameters.quotes, _File) and "quotes" not in names:
        raise ValidationError('quotes: source = "file" needs the input quotes, a CSV in data/')
    if isinstance(parameters.quotes, _Synthetic) and "quotes" in names:
        raise ValidationError('quotes: source = "synthetic" takes no quotes file')


# --- the quotes -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Quote:
    expiry: date
    strike: float
    option_type: OptionType
    bid: float
    ask: float


@dataclass
class _Expiry:
    """One expiry's carry and the quotes that enter its fit."""

    expiry: date
    time: float
    discount: float
    forward: float
    source: str
    residual: float
    k: list[float]
    w: list[float]
    bid_vol: list[float]
    ask_vol: list[float]


def _synthetic(p: _Parameters, q: _Synthetic, seed: int) -> list[_Quote]:
    times = [year_fraction(p.valuation_date, e, p.day_count) for e in q.expiries]
    made = synthetic_quotes(spot=p.spot, rate=q.rate, dividend_yield=q.dividend_yield, times=times,
                            atm_volatility=q.atm_volatility, parameters=q.parameters,
                            moneyness=q.moneyness, noise=q.noise, spread=q.spread,
                            rng=np.random.default_rng([seed, 0]))  # fmt: skip
    dated = dict(zip(times, q.expiries, strict=True))
    return [_Quote(dated[m.time], m.strike, m.option_type, m.bid, m.ask) for m in made]


def _read(path: Path) -> list[_Quote]:
    if "data" not in path.parent.parts:
        raise ValidationError(
            f"the quotes file {path.name} must be in the data/ folder, which git ignores: "
            "imported quotes stay local"
        )
    frame = pd.read_csv(path, dtype={"type": str})
    if tuple(frame.columns) != _COLUMNS:
        raise ValidationError(f"the quotes file must have the columns {', '.join(_COLUMNS)}")
    out = []
    for row in frame.itertuples(index=False):
        try:
            expiry = date.fromisoformat(str(row.expiry))
            option_type = OptionType(str(row.type).strip().lower())
            strike, bid, ask = float(row.strike), float(row.bid), float(row.ask)  # type: ignore[arg-type]
        except ValueError as exc:
            raise ValidationError(f"the quotes file has a row it cannot read: {exc}") from None
        if not (math.isfinite(strike) and strike > 0):
            raise ValidationError(f"the quotes file has a strike that is not above zero: {strike}")
        out.append(_Quote(expiry, strike, option_type, bid, ask))
    if not out:
        raise ValidationError("the quotes file has no quotes")
    return out


def _implied(price: float, kind: OptionType, *, forward: float, strike: float, time: float,
             discount: float) -> float:  # fmt: skip
    """Return Black-76's implied volatility, or NaN where the price is outside its bounds."""
    try:
        return black76_implied_volatility(price, kind, forward=forward, strike=strike, time=time,
                                          discount=discount)  # fmt: skip
    except ValidationError:
        return math.nan


def _vol(price: float, quote: _Quote, e: _Expiry) -> float:
    return _implied(price, quote.option_type, forward=e.forward, strike=quote.strike,
                    time=e.time, discount=e.discount)  # fmt: skip


def _bounds(quote: _Quote, mid: float, e: _Expiry) -> bool:
    if quote.option_type is OptionType.CALL:
        return e.discount * max(e.forward - quote.strike, 0.0) < mid < e.discount * e.forward
    return e.discount * max(quote.strike - e.forward, 0.0) < mid < e.discount * quote.strike


def _carry(p: _Parameters, expiry: date, time: float,
           live: list[_Quote]) -> tuple[float, float, str, float] | str:  # fmt: skip
    """Return (discount, forward, source, largest residual), or why there is none."""
    calls = {q.strike: q for q in live if q.option_type is OptionType.CALL}
    puts = {q.strike: q for q in live if q.option_type is OptionType.PUT}
    both = sorted(set(calls) & set(puts))
    if len(both) >= 2:
        try:
            line = parity_forward(both, [(calls[k].bid + calls[k].ask) / 2 for k in both],
                                  [(puts[k].bid + puts[k].ask) / 2 for k in both], time=time,
                                  nearest=min(PARITY_STRIKES, len(both)))  # fmt: skip
        except ValidationError as exc:
            reason = f"parity failed: {exc}"
        else:
            return (line.discount, line.forward, "parity",
                    float(np.max(np.abs(line.residuals))))  # fmt: skip
    else:
        reason = "fewer than two strikes with a call and a put"
    q = p.quotes
    if isinstance(q, _File) and q.rate is not None and q.dividend_yield is not None:
        forward = p.spot * math.exp((q.rate - q.dividend_yield) * time)
        return math.exp(-q.rate * time), forward, "stated rate and yield", math.nan
    return f"no forward: {reason}, and no rate and dividend_yield given"


def _prepare(p: _Parameters, quotes: list[_Quote]) -> tuple[pd.DataFrame, list[_Expiry]]:
    rows: list[dict[str, object]] = []
    expiries: list[_Expiry] = []
    for expiry in sorted({q.expiry for q in quotes}):
        group = sorted((q for q in quotes if q.expiry == expiry),
                       key=lambda q: (q.strike, q.option_type.value))  # fmt: skip
        time = year_fraction(p.valuation_date, expiry, p.day_count)
        reasons: dict[int, str] = {}
        for i, q in enumerate(group):
            if expiry <= p.valuation_date:
                reasons[i] = "expired"
            elif not (math.isfinite(q.bid) and q.bid > 0):
                reasons[i] = "no bid"
            elif not (math.isfinite(q.ask) and q.ask >= q.bid):
                reasons[i] = "the ask is missing or below the bid"
        live = [q for i, q in enumerate(group) if i not in reasons]
        carry = _carry(p, expiry, time, live) if live else "no quotes left"
        if isinstance(carry, str):
            for i, q in enumerate(group):
                rows.append(_quote_row(q, time, math.nan, math.nan, (math.nan,) * 3,
                                       reasons.get(i, carry)))  # fmt: skip
            continue
        e = _Expiry(expiry, time, carry[0], carry[1], carry[2], carry[3], [], [], [], [])
        chosen: list[tuple[int, dict[str, object]]] = []
        for i, q in enumerate(group):
            k = math.log(q.strike / e.forward)
            mid = (q.bid + q.ask) / 2
            vols = (_vol(q.bid, q, e), _vol(mid, q, e), _vol(q.ask, q, e))
            reason = reasons.get(i, "")
            if not reason and not _bounds(q, mid, e):
                reason = "the mid is outside its no-arbitrage bounds"
            if not reason and (q.option_type is OptionType.PUT) != (q.strike < e.forward):
                reason = "in the money: the out-of-the-money option at this strike is used"
            row = _quote_row(q, time, e.forward, k, vols, reason)
            rows.append(row)
            if not reason:
                chosen.append((len(rows) - 1, row))
        if len(chosen) < _MIN_QUOTES:
            for index, _ in chosen:
                rows[index]["used"] = False
                rows[index]["reason"] = (f"the expiry has {len(chosen)} quotes for the fit, fewer "
                                         f"than {_MIN_QUOTES}")  # fmt: skip
            continue
        for _, row in chosen:
            vol = float(row["mid_volatility"])  # type: ignore[arg-type]
            e.k.append(float(row["log_moneyness"]))  # type: ignore[arg-type]
            e.w.append(vol * vol * time)
            e.bid_vol.append(float(row["bid_volatility"]))  # type: ignore[arg-type]
            e.ask_vol.append(float(row["ask_volatility"]))  # type: ignore[arg-type]
        expiries.append(e)
    return pd.DataFrame(rows), expiries


def _quote_row(q: _Quote, time: float, forward: float, k: float,
               vols: tuple[float, float, float], reason: str) -> dict[str, object]:  # fmt: skip
    return {"expiry": q.expiry.isoformat(), "time": time, "strike": q.strike,
            "type": q.option_type.value, "bid": q.bid, "ask": q.ask, "forward": forward,
            "log_moneyness": k, "bid_volatility": vols[0], "mid_volatility": vols[1],
            "ask_volatility": vols[2], "used": not reason, "reason": reason}  # fmt: skip


# --- the fit and the checks -------------------------------------------------------------------


def _fit(p: _Parameters, expiries: list[_Expiry]) -> tuple[list[SviSlice], list[tuple[float, ...]]]:
    """Return a slice per expiry and its residuals in total variance."""
    if p.fit == "svi":
        fits = [fit_svi(e.k, e.w, time=e.time) for e in expiries]
        return [f.slice for f in fits], [f.residuals for f in fits]
    joint = fit_ssvi([e.time for e in expiries], [np.array(e.k) for e in expiries],
                     [np.array(e.w) for e in expiries])  # fmt: skip
    return list(joint.slices), list(joint.residuals)


def _fit_table(expiries: list[_Expiry], slices: list[SviSlice]) -> pd.DataFrame:
    rows = []
    for e, piece in zip(expiries, slices, strict=True):
        k = np.array(e.k)
        fitted = piece.implied_volatility(k)
        quoted = np.sqrt(np.array(e.w) / e.time)
        bid, ask = np.array(e.bid_vol), np.array(e.ask_vol)
        known = np.isfinite(bid) & np.isfinite(ask)
        inside = (fitted >= bid) & (fitted <= ask)
        rows.append(
            {
                "expiry": e.expiry.isoformat(),
                "time": e.time,
                "quotes": k.size,
                "a": piece.a,
                "b": piece.b,
                "m": piece.m,
                "rho": piece.rho,
                "sigma": piece.sigma,
                "rmse_points": 100 * float(np.sqrt(np.mean((fitted - quoted) ** 2))),
                "largest_error_points": 100 * float(np.max(np.abs(fitted - quoted))),
                "inside_spread": float(np.mean(inside[known])) if known.any() else math.nan,
                "lowest_strike_k": float(k.min()),
                "highest_strike_k": float(k.max()),
            }
        )
    return pd.DataFrame(rows)


def _checks(surface: VolSurface, expiries: list[_Expiry], p: _Parameters) -> pd.DataFrame:
    result = check_surface(surface, CHECK_GRID)
    rows: list[dict[str, object]] = []
    for e, c in zip(expiries, result.butterflies, strict=True):
        inside = min(e.k) <= c.at <= max(e.k)
        rows.append({"check": "butterfly", "expiry": e.expiry.isoformat(), "later_expiry": "",
                     "value": c.minimum, "at_log_moneyness": c.at,
                     "inside_quotes": inside if c.minimum < 0 else math.nan,
                     "left_wing": c.left_wing, "right_wing": c.right_wing,
                     "passed": c.passed})  # fmt: skip
    for (a, b), pair in zip(itertools.pairwise(expiries), result.calendars,
                         strict=True):  # fmt: skip
        low, high = max(min(a.k), min(b.k)), min(max(a.k), max(b.k))
        inside = low <= pair.at <= high
        rows.append({"check": "calendar", "expiry": a.expiry.isoformat(),
                     "later_expiry": b.expiry.isoformat(), "value": pair.minimum,
                     "at_log_moneyness": pair.at,
                     "inside_quotes": inside if pair.minimum < 0 else math.nan,
                     "left_wing": math.nan, "right_wing": math.nan,
                     "passed": pair.passed})  # fmt: skip
    q = p.quotes
    if isinstance(q, _Synthetic):
        for e in expiries:
            true_forward = p.spot * math.exp((q.rate - q.dividend_yield) * e.time)
            true_discount = math.exp(-q.rate * e.time)
            gap = max(abs(e.forward / true_forward - 1), abs(e.discount / true_discount - 1))
            rows.append({"check": "forward", "expiry": e.expiry.isoformat(), "later_expiry": "",
                         "value": gap, "at_log_moneyness": math.nan, "inside_quotes": math.nan,
                         "left_wing": math.nan, "right_wing": math.nan,
                         "passed": gap <= _FORWARD_TOLERANCE})  # fmt: skip
    return pd.DataFrame(rows)


def _verdict(checks: pd.DataFrame) -> str:
    failed = checks[~checks["passed"].astype(bool)]
    if failed.empty:
        return "The fitted surface is free of static arbitrage on the checked grid."
    arbitrage = failed[failed["check"] != "forward"]
    if arbitrage.empty:
        return "The surface is free of static arbitrage, but a forward differs from the true one."
    outside = arbitrage["inside_quotes"].eq(False).sum()
    return (f"The fitted surface has static arbitrage: {len(arbitrage)} checks fail, "
            f"{outside} of them beyond the quoted strikes, where the fit's wings, not the quotes, "
            "decide; local volatility is refused where it is not defined.")  # fmt: skip


# --- the surface, local volatility and the values ---------------------------------------------


def _times(expiries: list[_Expiry]) -> list[tuple[float, str]]:
    """Return the grid's times: each expiry, and halfway before it."""
    out, previous = [], 0.0
    for e in expiries:
        out.append(((previous + e.time) / 2, ""))
        out.append((e.time, e.expiry.isoformat()))
        previous = e.time
    return out


def _grids(model: LocalVolatility, expiries: list[_Expiry]) -> tuple[pd.DataFrame, pd.DataFrame]:
    surface_rows, local_rows = [], []
    for t, label in _times(expiries):
        forward = model.forward(t)
        for k in SURFACE_GRID:
            strike = forward * math.exp(float(k))
            implied = float(model.implied_volatility(strike, t))
            if label:
                surface_rows.append({"log_moneyness": float(k), "expiry": label, "time": t,
                                     "strike": strike, "implied_volatility": implied,
                                     "total_variance": implied * implied * t})  # fmt: skip
            try:
                local, reason = float(model.volatility(strike, t)), ""
            except ValidationError as exc:
                local, reason = math.nan, str(exc)
            local_rows.append({"log_moneyness": float(k), "time": t, "expiry": label,
                               "strike": strike, "local_volatility": local,
                               "implied_volatility": implied, "reason": reason})  # fmt: skip
    return (pd.DataFrame(surface_rows).set_index("log_moneyness"),
            pd.DataFrame(local_rows).set_index("log_moneyness"))  # fmt: skip


def _round_trip(model: LocalVolatility, quotes: pd.DataFrame, settings: _Settings,
                seed: int) -> pd.DataFrame:  # fmt: skip
    rows = []
    for i, q in enumerate(quotes[quotes["used"].astype(bool)].itertuples(index=False)):
        kind, strike, t = OptionType(q.type), float(q.strike), float(q.time)  # type: ignore[arg-type]
        forward, discount = model.forward(t), model.discount(t)
        surface = float(model.implied_volatility(strike, t))
        row: dict[str, object] = {"expiry": q.expiry, "strike": strike, "type": q.type,
                                  "surface_volatility": surface}  # fmt: skip
        try:
            grid = local_vol_grid(kind, model=model, strike=strike, time=t,
                                  spot_steps=settings.spot_steps,
                                  time_steps=max(settings.time_steps, len(model.surface.slices)),
                                  vega=False).price  # fmt: skip
            run = local_vol_monte_carlo(kind, model=model, strike=strike, time=t,
                                        paths=settings.paths,
                                        steps=max(settings.steps, 2 * len(model.surface.slices)),
                                        rng=np.random.default_rng([seed, 1, i]))  # fmt: skip
        except ValidationError as exc:
            row.update({"grid_value": math.nan, "grid_volatility": math.nan,
                        "grid_gap_points": math.nan, "monte_carlo_value": math.nan,
                        "standard_error": math.nan, "bias_estimate": math.nan,
                        "monte_carlo_volatility": math.nan, "monte_carlo_gap_points": math.nan,
                        "reason": str(exc)})  # fmt: skip
            rows.append(row)
            continue

        carry = {"forward": forward, "strike": strike, "time": t, "discount": discount}
        grid_vol = _implied(grid, kind, **carry)
        mc_vol = _implied(run.price.value, kind, **carry)
        row.update({"grid_value": grid, "grid_volatility": grid_vol,
                    "grid_gap_points": 100 * (grid_vol - surface),
                    "monte_carlo_value": run.price.value,
                    "standard_error": run.price.standard_error,
                    "bias_estimate": -run.bias.value, "monte_carlo_volatility": mc_vol,
                    "monte_carlo_gap_points": 100 * (mc_vol - surface), "reason": ""})  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def _prices(p: _Parameters, model: LocalVolatility, last_expiry: date) -> pd.DataFrame:
    rows = []
    last = model.surface.expiries[-1]
    for c in p.contracts:
        t = year_fraction(p.valuation_date, c.expiry, p.day_count)
        row: dict[str, object] = {"contract": c.name, "type": c.option_type.value,
                                  "strike": c.strike, "expiry": c.expiry.isoformat(),
                                  "barrier": "" if c.barrier is None else c.barrier[0].value,
                                  "level": math.nan if c.barrier is None else c.barrier[1],
                                  "currency": p.currency}  # fmt: skip
        empty = {"local_volatility_value": math.nan, "delta": math.nan, "gamma": math.nan,
                 "vega": math.nan, "atm_volatility": math.nan, "black_scholes_atm": math.nan,
                 "strike_volatility": math.nan, "black_scholes_strike": math.nan,
                 "smile_effect": math.nan}  # fmt: skip
        if t > last:
            reason = f"the expiry is beyond the surface's last, {last_expiry.isoformat()}"
            rows.append({**row, **empty, "reason": reason})
            continue
        try:
            value = local_vol_grid(c.option_type, model=model, strike=c.strike, time=t,
                                   spot_steps=p.settings.spot_steps,
                                   time_steps=max(p.settings.time_steps,
                                                  len(model.surface.slices)),
                                   barrier=c.barrier)  # fmt: skip
        except ValidationError as exc:
            rows.append({**row, **empty, "reason": str(exc)})
            continue
        rate = -math.log(model.discount(t)) / t
        dividend_yield = rate - math.log(model.forward(t) / p.spot) / t
        atm = float(model.implied_volatility(model.forward(t), t))
        own = float(model.implied_volatility(c.strike, t))

        def closed(sigma: float, c: _Contract = c, t: float = t, rate: float = rate,
                   dividend_yield: float = dividend_yield) -> float:  # fmt: skip
            if c.barrier is None:
                return bsm_value(c.option_type, spot=p.spot, strike=c.strike, time=t, rate=rate,
                                 dividend_yield=dividend_yield, volatility=sigma).price  # fmt: skip
            return barrier_value(
                c.option_type,
                c.barrier[0],
                spot=p.spot,
                strike=c.strike,
                barrier=c.barrier[1],
                time=t,
                rate=rate,
                dividend_yield=dividend_yield,
                volatility=sigma,
                rebate=0.0,
            )

        strike_value = closed(own)
        rows.append({**row, "local_volatility_value": value.price, "delta": value.delta,
                     "gamma": value.gamma, "vega": value.vega, "atm_volatility": atm,
                     "black_scholes_atm": closed(atm), "strike_volatility": own,
                     "black_scholes_strike": strike_value,
                     "smile_effect": value.price - strike_value, "reason": ""})  # fmt: skip
    return pd.DataFrame(rows)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    assert context.seed is not None  # needs_seed
    if isinstance(p.quotes, _Synthetic):
        raw = _synthetic(p, p.quotes, context.seed)
    else:
        raw = _read(context.inputs["quotes"])
    quotes, expiries = _prepare(p, raw)
    if not expiries:
        raise ValidationError(
            "no expiry has enough usable quotes for a fit: see the reasons in the quotes table"
        )
    slices, _ = _fit(p, expiries)
    surface = VolSurface(tuple(slices))
    model = LocalVolatility(surface=surface, spot=p.spot,
                            discounts=tuple(e.discount for e in expiries),
                            forwards=tuple(e.forward for e in expiries))  # fmt: skip
    forwards = pd.DataFrame([{"expiry": e.expiry.isoformat(), "time": e.time,
                              "discount": e.discount, "forward": e.forward,
                              "rate": -math.log(e.discount) / e.time, "source": e.source,
                              "largest_residual": e.residual} for e in expiries])  # fmt: skip
    checks = _checks(surface, expiries, p)
    surface_table, local_table = _grids(model, expiries)
    round_trip = _round_trip(model, quotes, p.settings, context.seed)
    tag = "descriptive"
    tables = {
        "quotes": Tagged(quotes, tag),
        "forwards": Tagged(forwards, tag),
        "fit": Tagged(_fit_table(expiries, slices), tag),
        "checks": Tagged(checks, tag),
        "surface": Tagged(surface_table, tag),
        "local_volatility": Tagged(local_table, tag),
        "round_trip": Tagged(round_trip, tag),
    }
    heston_scalars: dict[str, float] = {}
    prices = _prices(p, model, expiries[-1].expiry) if p.contracts else None
    if p.heston is not None:
        heston_tables, columns, heston_scalars, best = _heston(p, p.heston, expiries, model,
                                                               context.seed)  # fmt: skip
        tables.update({name: Tagged(frame, tag) for name, frame in heston_tables.items()})
        if prices is not None and columns is not None:
            prices = prices.merge(columns, on="contract", how="left")
            prices["model_gap"] = prices["heston_value"] - prices["local_volatility_value"]
            gaps = prices["model_gap"].abs().dropna()
            if not gaps.empty:
                heston_scalars["heston_largest_gap"] = float(gaps.max())
            if p.stochastic_local is not None:
                found = mixing.run(p.stochastic_local, model, best, _mixing_contracts(p, model),
                                   dates=_dates_of(p, expiries), times=_times(expiries),
                                   grid=[float(k) for k in SURFACE_GRID], prices=prices,
                                   seed=context.seed)  # fmt: skip
                tables.update({name: Tagged(t, tag) for name, t in found.tables.items()})
                heston_scalars.update(found.scalars)
    if prices is not None:
        tables["prices"] = Tagged(prices, tag)
    passed = checks["passed"].astype(bool)
    verdict = _verdict(checks)
    checks = pd.concat([checks, pd.DataFrame([{"check": "result", "expiry": "",
                                               "later_expiry": "", "passed": bool(passed.all()),
                                               "detail": verdict}])],
                       ignore_index=True)  # fmt: skip
    checks["detail"] = checks["detail"].fillna("")
    tables["checks"] = Tagged(checks, tag)
    scalars = {
        "quotes": Tagged(float(len(quotes)), tag),
        "quotes_used": Tagged(float(quotes["used"].astype(bool).sum()), tag),
        "expiries": Tagged(float(len(expiries)), tag),
        "checks_passed": Tagged(float(passed.sum()), tag),
        "checks_failed": Tagged(float((~passed).sum()), tag),
        "local_volatility_refused": Tagged(float((local_table["reason"] != "").sum()), tag),
        **{name: Tagged(value, tag) for name, value in heston_scalars.items()},
    }
    notice = [_SYNTHETIC_NOTICE if isinstance(p.quotes, _Synthetic) else _FILE_NOTICE]
    stated = [e.expiry.isoformat() for e in expiries if e.source != "parity"]
    if stated:
        notice.append(f"The expiries {', '.join(stated)} use the stated rate and yield, not "
                      "parity.")  # fmt: skip
    notice.extend((f"The fit is {'raw SVI per expiry' if p.fit == 'svi' else 'SSVI'}.",
                   verdict, _LOCAL_NOTICE))  # fmt: skip
    if p.heston is not None:
        notice.append(_HESTON_NOTICE)
    if p.stochastic_local is not None:
        notice.append(mixing.NOTICE)
    notice.append(ADVICE)
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _dates_of(p: _Parameters, expiries: list[_Expiry]) -> dict[float, str]:
    """Return the date of every expiry's time, the surface's and the contracts'."""
    dates = {year_fraction(p.valuation_date, c.expiry, p.day_count): c.expiry.isoformat()
             for c in p.contracts}  # fmt: skip
    return dates | {e.time: e.expiry.isoformat() for e in expiries}


def _mixing_contracts(p: _Parameters, model: LocalVolatility) -> list[mixing.MixingContract]:
    """Return each contract as the leverage's option, or why it is not valued (21.6)."""
    out = []
    for c in p.contracts:
        t = year_fraction(p.valuation_date, c.expiry, p.day_count)
        option = LeverageOption(c.option_type, c.strike, t, c.barrier)
        try:
            option.check(model)
        except ValidationError as exc:
            out.append(mixing.MixingContract(c.name, None, str(exc)))
        else:
            out.append(mixing.MixingContract(c.name, option, ""))
    return out


# --- Heston on the same quotes (17.6c) --------------------------------------------------------

_HESTON_NOTICE = (
    "Heston is calibrated to the same quotes: implied-volatility errors by least squares from a "
    "fixed grid of starts, the Feller condition reported, not imposed. Its stability is shown "
    "across the starts, across quotes redrawn uniformly within their bid-ask volatilities (the "
    "assumption: any price inside the spread is as consistent with the quotes as the mid), and "
    "by the condition number of J'J. A fitted kappa is not a measured speed of mean reversion."
)
_PERCENTILES = (5, 50, 95)
_NAMES = ("v0", "kappa", "theta", "sigma", "rho")


@dataclass(frozen=True)
class _HestonValue:
    value: float
    standard_error: float
    bias: float
    method: str


def _heston_settings(parameters: Mapping[str, object]) -> _HestonSettings | None:
    if "heston" not in parameters:
        return None
    spec = table(parameters, "heston", required={"starts", "redraws", "paths", "steps"},
                 optional=set())  # fmt: skip
    settings = _HestonSettings(whole(spec, "starts", minimum=1), whole(spec, "redraws", minimum=2),
                               whole(spec, "paths", minimum=MIN_PATHS),
                               whole(spec, "steps", minimum=2))  # fmt: skip
    heston_starts(settings.starts, 0.04)  # refuses more starts than the grid has
    if settings.paths % 2 or settings.steps % 2:
        raise ValidationError("heston: paths and steps must be even")
    return settings


def _heston_quotes(expiries: list[_Expiry]) -> tuple[HestonQuotes, Array, Array]:
    """Return the fitted quotes as Heston's, and their bid and ask volatilities."""
    rows = [(e.time, e.forward, e.discount, e.forward * math.exp(k), math.sqrt(w / e.time), b, a)
            for e in expiries
            for k, w, b, a in zip(e.k, e.w, e.bid_vol, e.ask_vol, strict=True)]  # fmt: skip
    columns = [np.array([row[i] for row in rows]) for i in range(7)]
    return HestonQuotes(*columns[:5]), columns[5], columns[6]


def _heston_contract_value(p: _Parameters, c: _Contract, model: LocalVolatility,
                           parameters: HestonParameters, settings: _HestonSettings,
                           seed: int, index: int) -> _HestonValue:  # fmt: skip
    t = year_fraction(p.valuation_date, c.expiry, p.day_count)
    forward, discount = model.forward(t), model.discount(t)
    if c.barrier is None:
        price = heston_cos(c.option_type, forward=forward, strikes=[c.strike], time=t,
                           discount=discount, parameters=parameters).price  # fmt: skip
        return _HestonValue(float(price[0]), math.nan, math.nan, "COS")
    rate = -math.log(discount) / t
    market = Market(valuation_date=p.valuation_date, spot=p.spot, volatility=0.2,  # not used
                    rates=FlatRate(rate),
                    dividends=DividendYield(rate - math.log(forward / p.spot) / t),
                    day_count=p.day_count)  # fmt: skip
    barrier = Barrier(c.barrier[0], c.barrier[1])
    contract = OptionContract(c.option_type, ExerciseStyle.EUROPEAN, c.strike, c.expiry,
                              p.underlying, p.currency, barrier)  # fmt: skip
    found = heston_monte_carlo(contract, market, parameters, scheme="qe_m", steps=settings.steps,
                               paths=settings.paths, antithetic=True, control_variate=True,
                               seed=np.random.SeedSequence([seed, 3, index]))  # fmt: skip
    return _HestonValue(found.price.value, found.price.standard_error, found.bias.value,
                        "paths, QE-M with the bridge")  # fmt: skip


def _heston_values(p: _Parameters, model: LocalVolatility, parameters: HestonParameters,
                   settings: _HestonSettings,
                   seed: int) -> dict[str, _HestonValue | str]:  # fmt: skip
    """Return each contract's Heston value, or why it has none."""
    last = model.surface.expiries[-1]
    out: dict[str, _HestonValue | str] = {}
    for index, c in enumerate(p.contracts):
        t = year_fraction(p.valuation_date, c.expiry, p.day_count)
        if t > last:
            out[c.name] = "the expiry is beyond the surface's last"
            continue
        try:
            out[c.name] = _heston_contract_value(p, c, model, parameters, settings, seed, index)
        except ValidationError as exc:
            out[c.name] = str(exc)
    return out


_HestonTables = tuple[dict[str, pd.DataFrame], pd.DataFrame | None, dict[str, float],
                      HestonParameters]  # fmt: skip


def _heston(p: _Parameters, settings: _HestonSettings, expiries: list[_Expiry],
            model: LocalVolatility, seed: int) -> _HestonTables:  # fmt: skip
    """Return Heston's tables, its columns for ``prices``, its scalars and the best fit."""
    quotes, bid, ask = _heston_quotes(expiries)
    starts = heston_starts(settings.starts, float(np.mean(quotes.volatility**2)))
    fit = calibrate_heston(quotes, starts)
    known = np.isfinite(bid) & np.isfinite(ask)
    model_vol = fit.model_volatility
    inside = (model_vol >= bid) & (model_vol <= ask)
    redrawn = []
    for r in range(settings.redraws):
        u = np.random.default_rng([seed, 2, r]).uniform(size=len(quotes))
        volatility = np.where(known, bid + u * (np.where(known, ask, 0) - np.where(known, bid, 0)),
                              quotes.volatility)  # fmt: skip
        again = HestonQuotes(quotes.time, quotes.forward, quotes.discount, quotes.strike,
                             volatility)  # fmt: skip
        redrawn.append(calibrate_heston(again, (fit.parameters,)))
    best = fit.parameters
    summary = pd.DataFrame([{
        **{name: getattr(best, name) for name in _NAMES}, "feller_gap": best.feller_gap,
        "quotes": len(quotes), "rmse_points": 100 * fit.rmse,
        "largest_error_points": 100 * fit.largest_error,
        "inside_spread": float(np.mean(inside[known])) if known.any() else math.nan,
        "condition_number": fit.condition_number, "starts": settings.starts,
        "redraws": settings.redraws,
    }])  # fmt: skip
    k = np.log(quotes.strike / quotes.forward)
    expiry_of = {e.time: e.expiry.isoformat() for e in expiries}
    quote_rows = pd.DataFrame({
        "expiry": [expiry_of[float(t)] for t in quotes.time], "time": quotes.time,
        "strike": quotes.strike,
        "type": ["put" if s < f else "call" for s, f in zip(quotes.strike, quotes.forward,
                                                           strict=True)],
        "log_moneyness": k, "quote_volatility": quotes.volatility, "bid_volatility": bid,
        "ask_volatility": ask, "model_volatility": model_vol, "error_points": 100 * fit.errors,
        "inside_spread": [bool(x) if ok else math.nan for x, ok in zip(inside, known,
                                                                        strict=True)],
    })  # fmt: skip
    stability: list[dict[str, object]] = []
    for i, one in enumerate(fit.fits):
        stability.append({"part": "start", "row": f"start {i + 1}",
                          **{f"start_{name}": getattr(one.start, name) for name in _NAMES},
                          **{name: getattr(one.parameters, name) for name in _NAMES},
                          "feller_gap": one.parameters.feller_gap,
                          "rmse_points": 100 * one.rmse,
                          "evaluations": float(one.evaluations)})  # fmt: skip
    for r, refit in enumerate(redrawn):
        one = refit.fits[0]
        stability.append({"part": "redraw", "row": f"redraw {r + 1}",
                          **{name: getattr(one.parameters, name) for name in _NAMES},
                          "feller_gap": one.parameters.feller_gap,
                          "rmse_points": 100 * one.rmse,
                          "evaluations": float(one.evaluations)})  # fmt: skip
    for q in _PERCENTILES:
        stability.append({"part": "redraws", "row": f"p{q}",
                          **{name: float(np.percentile([getattr(c.parameters, name)
                                                        for c in redrawn], q))
                             for name in _NAMES},
                          "feller_gap": float(np.percentile([c.parameters.feller_gap
                                                             for c in redrawn], q)),
                          "rmse_points": float(np.percentile([100 * c.rmse for c in redrawn],
                                                             q)),
                          "evaluations": math.nan})  # fmt: skip
    tables = {
        "heston": summary,
        "heston_fit": quote_rows,
        "heston_stability": pd.DataFrame(stability),
    }
    scalars = {
        "heston_rmse_points": 100 * fit.rmse,
        "heston_condition_number": fit.condition_number,
    }
    if not p.contracts:
        return tables, None, scalars, best
    values = _heston_values(p, model, best, settings, seed)
    spread = [_heston_values(p, model, c.parameters, settings, seed) for c in redrawn]
    rows = []
    for c in p.contracts:
        found = values[c.name]
        row: dict[str, object] = {"contract": c.name}
        if isinstance(found, str):
            row.update({"heston_value": math.nan, "heston_standard_error": math.nan,
                        "heston_bias": math.nan, "heston_method": "",
                        **{f"heston_p{q}": math.nan for q in _PERCENTILES},
                        "heston_reason": found})  # fmt: skip
        else:
            draws = [v.value for s in spread if isinstance(v := s[c.name], _HestonValue)]
            row.update({"heston_value": found.value,
                        "heston_standard_error": found.standard_error,
                        "heston_bias": found.bias, "heston_method": found.method,
                        **{f"heston_p{q}": float(np.percentile(draws, q)) if draws else math.nan
                           for q in _PERCENTILES},
                        "heston_reason": ""})  # fmt: skip
        rows.append(row)
    return tables, pd.DataFrame(rows), scalars, best


# --- the schema -------------------------------------------------------------------------------

_RATE = s.number("rate", "The continuously compounded rate a year.",
                 "Il tasso a capitalizzazione continua all'anno.", unit="fraction")  # fmt: skip
_YIELD = s.number("dividend_yield", "The continuous dividend yield a year.",
                  "Il rendimento da dividendi continuo all'anno.", unit="fraction")  # fmt: skip

SCHEMA = KindSchema(
    inputs=(
        s.file(
            "quotes",
            'With source = "file": a CSV in data/ with the columns expiry, strike, type (call '
            "or put), bid and ask.",
            'Con source = "file": un CSV in data/ con le colonne expiry, strike, type (call o '
            "put), bid e ask.",
            required=False,
        ),
    ),
    parameters=(
        s.text("underlying", "The underlying's name.", "Il nome del sottostante."),
        s.currency(
            "currency",
            "The currency of the strikes and the values.",
            "La valuta degli strike e dei valori.",
        ),
        s.day("valuation_date", "The date of the quotes.", "La data delle quotazioni."),
        s.number(
            "spot",
            "The spot price on that date.",
            "Il prezzo spot in quella data.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        s.choice(
            "day_count",
            "How dates become years.",
            "Come le date diventano anni.",
            tuple(sorted(_DAY_COUNTS)),
        ),
        s.choice(
            "fit",
            "svi (raw SVI per expiry) or ssvi (one SSVI surface).",
            "svi (SVI per scadenza) o ssvi (una superficie SSVI).",
            tuple(sorted(_FITS)),
        ),
        s.variant(
            "quotes",
            "Synthetic quotes from a stated SSVI surface, or a file of quotes.",
            "Quotazioni sintetiche da una superficie SSVI indicata, o un file di quotazioni.",
            "source",
            {
                "synthetic": (
                    _RATE,
                    _YIELD,
                    s.listing(
                        "expiries",
                        "The expiries, increasing.",
                        "Le scadenze, crescenti.",
                        s.day("expiry", "An expiry.", "Una scadenza."),
                    ),
                    s.listing(
                        "atm_volatility",
                        "The at-the-money volatility per expiry.",
                        "La volatilità at-the-money per scadenza.",
                        s.number(
                            "volatility",
                            "A volatility.",
                            "Una volatilità.",
                            minimum=0.0,
                            open_minimum=True,
                            unit="fraction",
                        ),
                    ),
                    s.number(
                        "rho",
                        "SSVI's correlation, between -1 and 1.",
                        "La correlazione di SSVI, tra -1 e 1.",
                        minimum=-1.0,
                        maximum=1.0,
                        open_minimum=True,
                        open_maximum=True,
                    ),
                    s.number(
                        "eta",
                        "SSVI's eta, with eta (1 + |rho|) at most 2.",
                        "L'eta di SSVI, con eta (1 + |rho|) al massimo 2.",
                        minimum=0.0,
                        open_minimum=True,
                    ),
                    s.number(
                        "gamma",
                        "SSVI's gamma, above 0 and at most 1/2.",
                        "Il gamma di SSVI, sopra 0 e al massimo 1/2.",
                        minimum=0.0,
                        maximum=0.5,
                        open_minimum=True,
                    ),
                    s.listing(
                        "moneyness",
                        "Log-moneyness k / sqrt(T) of the strikes.",
                        "La log-moneyness k / sqrt(T) degli strike.",
                        s.number("point", "A point.", "Un punto."),
                    ),
                    s.number(
                        "noise",
                        "The quotes' noise, a standard deviation in volatility.",
                        "Il rumore delle quotazioni, una deviazione standard in volatilità.",
                        minimum=0.0,
                        unit="fraction",
                    ),
                    s.number(
                        "spread",
                        "The bid-ask spread in volatility.",
                        "Lo spread denaro-lettera in volatilità.",
                        minimum=0.0,
                        unit="fraction",
                    ),
                ),
                "file": (
                    s.number(
                        "rate",
                        "Optional: the rate for expiries parity cannot serve.",
                        "Facoltativo: il tasso per le scadenze dove la parità non basta.",
                        unit="fraction",
                        required=False,
                    ),
                    s.number(
                        "dividend_yield",
                        "Optional, with rate: the dividend yield.",
                        "Facoltativo, con rate: il rendimento da dividendi.",
                        unit="fraction",
                        required=False,
                    ),
                ),
            },
        ),
        s.table(
            "local_volatility",
            "The grid and Monte Carlo under local volatility.",
            "La griglia e il Monte Carlo sotto volatilità locale.",
            (
                s.integer(
                    "spot_steps",
                    "The grid's steps in the spot.",
                    "I passi della griglia nello spot.",
                    minimum=4,
                    unit="steps",
                ),
                s.integer(
                    "time_steps",
                    "The grid's steps in time.",
                    "I passi della griglia nel tempo.",
                    minimum=2,
                    unit="steps",
                ),
                s.integer(
                    "paths",
                    "Monte Carlo paths, even (antithetic pairs).",
                    "Percorsi Monte Carlo, pari (coppie antitetiche).",
                    minimum=100,
                    unit="paths",
                ),
                s.integer(
                    "steps",
                    "Monte Carlo time steps, even.",
                    "Passi temporali Monte Carlo, pari.",
                    minimum=2,
                    unit="steps",
                ),
            ),
        ),
        s.table(
            "heston",
            "Optional: Heston calibrated to the same quotes, its stability, and the contracts "
            "under it.",
            "Facoltativo: Heston calibrato sulle stesse quotazioni, la sua stabilità e i "
            "contratti sotto di esso.",
            (
                s.integer(
                    "starts",
                    "Starts from a fixed grid, 1 to 8; the best fit wins.",
                    "Partenze da una griglia fissa, da 1 a 8; vince l'adattamento migliore.",
                    minimum=1,
                    maximum=8,
                    unit="starts",
                ),
                s.integer(
                    "redraws",
                    "Quotes redrawn within the spread, each recalibrated, at least 2.",
                    "Quotazioni riestratte nello spread, ognuna ricalibrata, almeno 2.",
                    minimum=2,
                    unit="redraws",
                ),
                s.integer(
                    "paths",
                    "Paths for a barrier under Heston, even.",
                    "Percorsi per una barriera sotto Heston, pari.",
                    minimum=1024,
                    unit="paths",
                ),
                s.integer(
                    "steps",
                    "Time steps for a barrier under Heston, even.",
                    "Passi temporali per una barriera sotto Heston, pari.",
                    minimum=2,
                    unit="steps",
                ),
            ),
            required=False,
        ),
        mixing.FIELD,
        s.records(
            "contracts",
            "Optional: options to value under local volatility, vanilla or with a barrier.",
            "Facoltativo: opzioni da valutare sotto volatilità locale, vanilla o con barriera.",
            (
                s.text(
                    "name",
                    "A short key: lower-case letters, digits, underscores.",
                    "Una chiave breve: minuscole, cifre, trattini bassi.",
                ),
                s.choice("type", "Call or put.", "Call o put.", ("call", "put")),
                s.number(
                    "strike",
                    "The strike.",
                    "Lo strike.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="currency units",
                ),
                s.day("expiry", "The expiry date.", "La data di scadenza."),
                s.table(
                    "barrier",
                    "Optional: a barrier watched continuously, no rebate.",
                    "Facoltativo: una barriera osservata in continuo, senza rebate.",
                    (
                        s.choice(
                            "type",
                            "Down or up, in or out.",
                            "Sotto o sopra, in o out.",
                            tuple(sorted(k.value for k in BarrierKind)),
                        ),
                        s.number(
                            "level",
                            "The barrier.",
                            "La barriera.",
                            minimum=0.0,
                            open_minimum=True,
                            unit="currency units",
                        ),
                    ),
                    required=False,
                ),
            ),
            required=False,
        ),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Volatility surfaces: SVI or SSVI fitted to quotes, their static arbitrage, Dupire's "
        "local volatility and values under it, Heston calibrated to the same quotes, and "
        "stochastic local volatility between the two"
    ),
    inputs=(),
    needs_seed=True,
    parameters=(
        "underlying",
        "currency",
        "valuation_date",
        "spot",
        "day_count",
        "fit",
        "quotes",
        "local_volatility",
    ),
    parse=_parse,
    run=_run,
    optional_inputs=("quotes",),
    optional_parameters=("contracts", "heston", "stochastic_local"),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
