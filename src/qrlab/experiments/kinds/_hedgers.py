"""The hedgers a ``hedging_lab`` run compares beside its fixed dates (design note 21.5).

``[parameters.compare]`` asks for them, each line optional:

- ``leland``: the delta at Leland's volatility, at every frequency of ``rebalance_every``;
- ``risk_aversions``: Whalley and Wilmott's band around the delta, one for each;
- ``fixed_bands``: a band of a fixed half-width, in shares, one for each;
- ``heston_deltas``: the model's delta or the minimum-variance one, in a Heston world only, at
  every frequency; ``bands_around`` says which delta the bands are drawn around;
- ``second_option``: another option of the same underlying that expires later, in a Heston
  world only, at every frequency, with a cost and a limit of its own.

All of them hedge on the run's paths, and the Black-Scholes ones at the first hedge volatility.
The bands are looked at every day of the grid. A Heston hedger knows the world's parameters and
the day's variance: a best case.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.typing import NDArray

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ExerciseStyle,
    GbmWorld,
    Hedge,
    HedgeOutcome,
    HestonGreeks,
    HestonParameters,
    HestonWorld,
    Market,
    OptionContract,
    OptionType,
    Position,
    SecondOption,
    VegaNeutralHedge,
    World,
    WorldPaths,
    bs_delta,
    bs_gamma,
    hedge_paths,
    heston_surface,
    leland_volatility,
    minimum_variance_delta,
    vega_neutral_hedge,
    whalley_wilmott_band,
)
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import boolean, choice, day, number, table

__all__ = [
    "COMPARE_FIELD",
    "DELTAS",
    "FIXED_DATES",
    "Compare",
    "Hedger",
    "HedgerSetting",
    "SecondContract",
    "compare_hedgers",
    "parse_compare",
    "positive_numbers",
]

Array = NDArray[np.float64]

FIXED_DATES = "Fixed dates"
_LELAND = "Leland's volatility"
_RISK_BAND = "Band by risk aversion"
_FIXED_BAND = "Band of fixed width"
_DELTA_NAMES = {"model": "Heston's delta", "minimum_variance": "Minimum-variance delta"}
_SECOND = "With a second option"
DELTAS = tuple(_DELTA_NAMES)
_AROUND = ("black_scholes", "minimum_variance")


@dataclass(frozen=True)
class SecondContract:
    """The second option, its own trading cost and the most units of it held."""

    contract: OptionContract
    cost: float
    max_units: float


@dataclass(frozen=True)
class Compare:
    """What ``[parameters.compare]`` asks for."""

    leland: bool = False
    risk_aversions: tuple[float, ...] = ()
    fixed_bands: tuple[float, ...] = ()
    heston_deltas: tuple[str, ...] = ()
    bands_around: str = "black_scholes"
    second: SecondContract | None = None


def positive_numbers(parent: Mapping[str, object], key: str) -> tuple[float, ...]:
    """Return a non-empty list of different numbers, each above zero."""
    value = parent[key]
    if (not isinstance(value, list) or not value
            or not all(type(v) in (int, float) for v in value)):  # fmt: skip
        raise ValidationError(f"{key} must be a non-empty list of numbers")
    out = tuple(float(v) for v in value)
    if any(not (math.isfinite(v) and v > 0) for v in out):
        raise ValidationError(f"every value of {key} must be above zero")
    if len(set(out)) != len(out):
        raise ValidationError(f"{key} gives a value twice")
    return out


# The configuration --------------------------------------------------------------------------


def _deltas(item: Mapping[str, object]) -> tuple[str, ...]:
    value = item["heston_deltas"]
    if not isinstance(value, list) or not value or any(v not in DELTAS for v in value):
        raise ValidationError(f"heston_deltas must be a non-empty list of {', '.join(DELTAS)}")
    if len(set(value)) != len(value):
        raise ValidationError("heston_deltas gives a value twice")
    return tuple(str(v) for v in value)


def _second(item: Mapping[str, object], first: OptionContract) -> SecondContract:
    keys = {"type", "strike", "expiry", "proportional_cost", "max_units"}
    value = table(item, "second_option", required=keys, optional=set())
    cost, units = number(value, "proportional_cost"), number(value, "max_units")
    if not 0 <= cost < 1:
        raise ValidationError(f"proportional_cost must be at least 0 and below 1, got {cost}")
    if units <= 0:
        raise ValidationError(f"max_units must be above zero, got {units}")
    contract = OptionContract(
        OptionType(choice(value, "type", {"call", "put"})), ExerciseStyle.EUROPEAN,
        number(value, "strike"), day(value, "expiry"), first.underlying, first.currency,
    )  # fmt: skip
    if contract.expiry <= first.expiry:
        raise ValidationError(
            f"it must expire after the option hedged ({first.expiry}), got {contract.expiry}"
        )
    return SecondContract(contract, cost, units)


def parse_compare(parameters: Mapping[str, object], *, contract: OptionContract, world: World,
                  position: Position, volatility: float, cost: float, step: float,
                  every: Sequence[int]) -> Compare | None:  # fmt: skip
    """Return the hedgers asked for, or ``None`` without ``[parameters.compare]``.

    ``volatility`` is the first hedge volatility, ``step`` the years of one day of the grid.
    """
    if "compare" not in parameters:
        return None
    lines = {"leland", "risk_aversions", "fixed_bands", "heston_deltas", "bands_around",
             "second_option"}  # fmt: skip
    item = table(parameters, "compare", required=set(), optional=lines)
    try:
        out = Compare(
            leland="leland" in item and boolean(item, "leland"),
            risk_aversions=positive_numbers(item, "risk_aversions")
            if "risk_aversions" in item else (),
            fixed_bands=positive_numbers(item, "fixed_bands") if "fixed_bands" in item else (),
            heston_deltas=_deltas(item) if "heston_deltas" in item else (),
            bands_around=choice(item, "bands_around", set(_AROUND))
            if "bands_around" in item else "black_scholes",
        )  # fmt: skip
        bands = bool(out.risk_aversions or out.fixed_bands)
        if not (out.leland or bands or out.heston_deltas or "second_option" in item):
            raise ValidationError("ask for at least one hedger, or leave the table out")
        if "bands_around" in item and not bands:
            raise ValidationError("bands_around needs risk_aversions or fixed_bands")
        if not isinstance(world, HestonWorld):
            for key, asked in (("heston_deltas", bool(out.heston_deltas)),
                               ("second_option", "second_option" in item),
                               ("bands_around = minimum_variance",
                                out.bands_around == "minimum_variance")):  # fmt: skip
                if asked:
                    raise ValidationError(f"{key} needs a Heston world: this one's variance is "
                                          "constant")  # fmt: skip
        if out.risk_aversions and cost == 0:
            raise ValidationError(
                "risk_aversions need a proportional_cost above zero: with no cost the band's "
                "width is zero. A fixed band works without costs"
            )
        if out.leland:
            for k in every:
                try:
                    leland_volatility(volatility, cost=cost, interval=k * step, position=position)
                except ValidationError as exc:
                    raise ValidationError(f"leland with rebalance_every {k}: {exc}") from None
        if "second_option" not in item:
            return out
        try:
            second = _second(item, contract)
        except ValidationError as exc:
            raise ValidationError(f"second_option: {exc}") from None
        return Compare(out.leland, out.risk_aversions, out.fixed_bands, out.heston_deltas,
                       out.bands_around, second)  # fmt: skip
    except ValidationError as exc:
        raise ValidationError(f"compare: {exc}") from None


# The hedges ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class HedgerSetting:
    """One hedger: its kind, and the one setting that tells it from the others of its kind."""

    name: str
    every: int
    risk_aversion: float = math.nan
    half_width: float = math.nan

    @property
    def detail(self) -> str:
        """Return the setting in words."""
        if not math.isnan(self.risk_aversion):
            return f"risk aversion {self.risk_aversion:g}"
        if not math.isnan(self.half_width):
            return f"{self.half_width:g} shares either way"
        return f"every {self.every} day{'' if self.every == 1 else 's'}"


@dataclass(frozen=True)
class Hedger:
    """A hedger's outcome with the costs and without, on the same paths.

    ``limited`` is the share of its dates and paths where the second option's units reached
    their limit, and not a number without one.
    """

    setting: HedgerSetting
    paid: HedgeOutcome
    free: HedgeOutcome
    limited: float = math.nan


@dataclass
class _Book:
    """What the hedgers need on each date, computed once and kept."""

    paths: WorldPaths
    times: Array
    contract: OptionContract
    rate: float
    dividend_yield: float
    parameters: HestonParameters | None
    second: SecondContract | None
    second_time: float
    first_greeks: dict[int, HestonGreeks] = field(default_factory=dict)
    second_greeks: dict[int, HestonGreeks] = field(default_factory=dict)
    pairs: dict[int, VegaNeutralHedge] = field(default_factory=dict)
    gammas: dict[int, Array] = field(default_factory=dict)

    def left(self, date: int) -> float:
        return float(self.times[-1]) - float(self.times[date])

    def _surface(self, contract: OptionContract, date: int, time: float) -> HestonGreeks:
        assert self.parameters is not None  # the configuration asks for a Heston world
        assert self.paths.variance is not None
        return heston_surface(contract.option_type, self.paths.spot[:, date],
                              self.paths.variance[:, date], strike=contract.strike, time=time,
                              rate=self.rate, dividend_yield=self.dividend_yield,
                              parameters=self.parameters)  # fmt: skip

    def first(self, date: int) -> HestonGreeks:
        if date not in self.first_greeks:
            self.first_greeks[date] = self._surface(self.contract, date, self.left(date))
        return self.first_greeks[date]

    def other(self, date: int) -> HestonGreeks:
        assert self.second is not None
        if date not in self.second_greeks:
            time = self.second_time - float(self.times[date])
            self.second_greeks[date] = self._surface(self.second.contract, date, time)
        return self.second_greeks[date]

    def pair(self, date: int) -> VegaNeutralHedge:
        assert self.second is not None
        if date not in self.pairs:
            self.pairs[date] = vega_neutral_hedge(self.first(date), self.other(date),
                                                  max_units=self.second.max_units)  # fmt: skip
        return self.pairs[date]

    def delta(self, name: str) -> Callable[[int], Array]:
        if name == "model":
            return lambda date: self.first(date).delta
        assert self.parameters is not None
        parameters = self.parameters
        return lambda date: minimum_variance_delta(self.first(date), self.paths.spot[:, date],
                                                   parameters)  # fmt: skip

    def black_scholes(self, volatility: float) -> Callable[[int], Array]:
        return lambda date: bs_delta(self.contract.option_type, self.paths.spot[:, date],
                                     strike=self.contract.strike, time=self.left(date),
                                     rate=self.rate, dividend_yield=self.dividend_yield,
                                     volatility=volatility)  # fmt: skip

    def risk_band(self, volatility: float, cost: float, risk: float) -> Callable[[int], Array]:
        def band(date: int) -> Array:
            spot, left = self.paths.spot[:, date], self.left(date)
            if date not in self.gammas:
                self.gammas[date] = bs_gamma(spot, strike=self.contract.strike, time=left,
                                             rate=self.rate, dividend_yield=self.dividend_yield,
                                             volatility=volatility)  # fmt: skip
            return whalley_wilmott_band(spot, self.gammas[date], cost=cost, risk_aversion=risk,
                                        time=left, rate=self.rate)  # fmt: skip

        return band


def _same_width(count: int, half: float, _date: int) -> Array:
    return np.full(count, half)


def compare_hedgers(compare: Compare, *, market: Market, contract: OptionContract, world: World,
                    paths: WorldPaths, times: Array, hedge: Hedge,
                    every: Sequence[int]) -> list[Hedger]:  # fmt: skip
    """Return every hedger's outcome on the run's paths, in the order of the configuration.

    ``hedge`` holds the premium, the first hedge volatility, the costs and the position.
    """
    second = compare.second
    book = _Book(
        paths=paths, times=times, contract=contract, rate=hedge.rate,
        dividend_yield=hedge.dividend_yield,
        parameters=None if isinstance(world, GbmWorld) else world.parameters,
        second=second,
        second_time=math.nan if second is None else market.time_to(second.contract.expiry),
    )  # fmt: skip

    def outcome(k: int, cost: float, target: Callable[[int], Array],
                band: Callable[[int], Array] | None = None,
                other: SecondOption | None = None) -> HedgeOutcome:  # fmt: skip
        terms = Hedge(hedge.option_type, hedge.strike, hedge.rate, hedge.dividend_yield,
                      hedge.premium, hedge.volatility, k, cost, hedge.position)  # fmt: skip
        return hedge_paths(paths.spot, times, terms, target, band=band, second=other)

    def both(setting: HedgerSetting, target: Callable[[int], Array],
             band: Callable[[int], Array] | None = None) -> Hedger:  # fmt: skip
        free = outcome(setting.every, 0.0, target, band)
        paid = free if hedge.cost == 0 else outcome(setting.every, hedge.cost, target, band)
        return Hedger(setting, paid, free)

    out = []
    if compare.leland:
        for k in every:
            volatility = leland_volatility(hedge.volatility, cost=hedge.cost,
                                           interval=k * float(times[1] - times[0]),
                                           position=hedge.position)  # fmt: skip
            out.append(both(HedgerSetting(_LELAND, k), book.black_scholes(volatility)))
    centre = (book.black_scholes(hedge.volatility) if compare.bands_around == "black_scholes"
              else book.delta("minimum_variance"))  # fmt: skip
    for risk in compare.risk_aversions:
        band = book.risk_band(hedge.volatility, hedge.cost, risk)
        out.append(both(HedgerSetting(_RISK_BAND, 1, risk_aversion=risk), centre, band))
    for half in compare.fixed_bands:
        setting = HedgerSetting(_FIXED_BAND, 1, half_width=half)
        out.append(both(setting, centre, partial(_same_width, paths.spot.shape[0], half)))
    for name in compare.heston_deltas:
        out += [both(HedgerSetting(_DELTA_NAMES[name], k), book.delta(name)) for k in every]
    if second is not None:
        for k in every:
            legs = [SecondOption(lambda date: book.other(date).value,
                                 lambda date: book.pair(date).units, cost)
                    for cost in (0.0, second.cost)]  # fmt: skip
            free = outcome(k, 0.0, lambda date: book.pair(date).shares, other=legs[0])
            paid = outcome(k, hedge.cost, lambda date: book.pair(date).shares, other=legs[1])
            dates = range(0, times.size - 1, k)
            limited = float(np.mean([book.pair(date).limited.mean() for date in dates]))
            out.append(Hedger(HedgerSetting(_SECOND, k), paid, free, limited))
    return out


# The schema ---------------------------------------------------------------------------------

COMPARE_FIELD = s.table(
    "compare",
    "Optional: other ways to hedge, compared with the fixed dates on the same paths. The "
    "Black-Scholes ones use the first hedge volatility.",
    "Facoltativo: altri modi di coprire, confrontati con le date fisse sugli stessi percorsi. "
    "Quelli di Black-Scholes usano la prima volatilità di copertura.",
    (
        s.boolean("leland", "Hedge at Leland's volatility, which takes the trading costs into "
                  "account, at every frequency.",
                  "Copri alla volatilità di Leland, che tiene conto dei costi, a ogni frequenza.",
                  required=False),
        s.listing("risk_aversions",
                  "Trade only when the hedge drifts out of Whalley and Wilmott's band: one band "
                  "for each risk aversion. A higher one gives a narrower band; it is per unit of "
                  "currency, so it depends on the position's size.",
                  "Opera solo quando la copertura esce dalla banda di Whalley e Wilmott: una banda "
                  "per ogni avversione al rischio. Più è alta, più la banda è stretta; è per unità "
                  "di valuta, quindi dipende dalla dimensione della posizione.",
                  s.number("risk_aversion", "A risk aversion.", "Un'avversione al rischio.",
                           minimum=0.0, open_minimum=True), required=False),
        s.listing("fixed_bands",
                  "Trade only when the hedge drifts by more than this many shares from the delta: "
                  "one band for each.",
                  "Opera solo quando la copertura si scosta dal delta di più di queste azioni: una "
                  "banda per ognuna.",
                  s.number("half_width", "Shares either way.", "Azioni per lato.", minimum=0.0,
                           open_minimum=True, unit="shares"), required=False),
        s.listing("heston_deltas",
                  "In a Heston world: hedge with the model's own delta or with the "
                  "minimum-variance one, at every frequency. The hedger knows the world's "
                  "parameters and the day's variance, a best case.",
                  "In un mondo di Heston: copri con il delta del modello o con quello a varianza "
                  "minima, a ogni frequenza. Chi copre conosce i parametri del mondo e la varianza "
                  "del giorno: è il caso migliore.",
                  s.choice("delta", "A delta.", "Un delta.", DELTAS), required=False),
        s.choice("bands_around",
                 "The delta the bands are drawn around; Black-Scholes's when left out.",
                 "Il delta attorno a cui sono le bande; quello di Black-Scholes se manca.",
                 _AROUND, required=False),
        s.table("second_option",
                "In a Heston world: hold another option too, on the same underlying, that takes "
                "away the risk of the volatility.",
                "In un mondo di Heston: tieni anche un'altra opzione sullo stesso sottostante, che "
                "toglie il rischio di volatilità.",
                (
                    s.choice("type", "Call or put.", "Call o put.", ("call", "put")),
                    s.number("strike", "The strike.", "Lo strike.", minimum=0.0,
                             open_minimum=True, unit="currency units"),
                    s.day("expiry", "The expiry date, after the hedged option's.",
                          "La data di scadenza, dopo quella dell'opzione coperta."),
                    s.number("proportional_cost",
                             "Its trading cost: a share of its value, each way. Options cost more "
                             "to trade than shares.",
                             "Il suo costo di negoziazione: una quota del suo valore, a ogni "
                             "passaggio. Le opzioni costano più delle azioni.",
                             minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction"),
                    s.number("max_units",
                             "The most units held, either way, for one option hedged. Without a "
                             "limit they explode where this option hardly reacts to the "
                             "volatility.",
                             "Le unità massime tenute, per lato, per ogni opzione coperta. Senza "
                             "limite esplodono dove questa opzione reagisce poco alla volatilità.",
                             minimum=0.0, open_minimum=True),
                ), required=False),
    ), required=False,
)  # fmt: skip
