"""Building an options strategy: ready shapes, conversions and the live figures (22.10c).

What the app's options page needs beside the form, without Qt:

- :data:`SHAPES` are the usual strategies. :func:`shape_legs` writes one as the ``legs`` and the
  ``units_held`` of an ``options_lab`` config: the shape is a way to fill the table and leaves
  no trace of its own in the config;
- :func:`reversed_legs` buys what was sold and sells what was bought;
- :func:`converted` writes a leg's strike, expiry or volatility in another way and keeps the
  leg: a strike of 105 on a price of 100 becomes 105 %, or its delta;
- :func:`preview` returns the tables of the run, from the run's own code, without running it;
  :func:`is_instant` says whether that is quick enough to follow every letter typed.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta

import pandas as pd

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.derivatives import ClosedForm, ExerciseStyle, leg_market
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _options_lab as lab_module
from qrlab.experiments.schema import check_parameters

__all__ = [
    "KIND",
    "SHAPES",
    "Preview",
    "Refusal",
    "Shape",
    "converted",
    "is_instant",
    "preview",
    "reason",
    "reversed_legs",
    "shape_legs",
    "shapes_for",
]

KIND = "options_lab"
"""The kind this module builds."""
Refusal = QrlabError
"""What the functions here raise when a strategy cannot be built or valued (for the app)."""
_DIGITS = 6  # decimals of a converted number: a millionth of a price, a day's thousandth


# ------------------------------------------------------------------------------ ready shapes
@dataclass(frozen=True)
class Shape:
    """A usual strategy.

    ``legs`` are ``(side, how many, type, steps from the price, later)``: a step is the width
    the user chooses, up or down from today's price, and a ``later`` leg ends on the far date.
    ``held`` is the underlying held for each option, in options' units.
    """

    key: str
    en: str
    it: str
    about_en: str
    about_it: str
    legs: tuple[tuple[str, int, str, int, bool], ...]
    held: int = 0

    def name(self, language: str) -> str:
        """Return its name."""
        return self.it if language == "it" else self.en

    def about(self, language: str) -> str:
        """Return what it is for, in a sentence."""
        return self.about_it if language == "it" else self.about_en

    @property
    def uses_width(self) -> bool:
        """Return whether some strike is away from today's price."""
        return any(steps for _, _, _, steps, _ in self.legs)

    @property
    def uses_far(self) -> bool:
        """Return whether some option ends later than the others."""
        return any(later for *_, later in self.legs)


SHAPES: tuple[Shape, ...] = (
    Shape("call", "A call", "Una call",
          "Gains if the price rises; the most you lose is what you paid.",
          "Guadagna se il prezzo sale; al massimo perdi quello che hai pagato.",
          (("buy", 1, "call", 0, False),)),
    Shape("put", "A put", "Una put",
          "Gains if the price falls; the most you lose is what you paid.",
          "Guadagna se il prezzo scende; al massimo perdi quello che hai pagato.",
          (("buy", 1, "put", 0, False),)),
    Shape("protective_put", "Protective put", "Put di protezione",
          "You hold the underlying and buy a floor under it.",
          "Possiedi il sottostante e compri un pavimento sotto il prezzo.",
          (("buy", 1, "put", -1, False),), held=1),
    Shape("covered_call", "Covered call", "Call coperta",
          "You hold the underlying and sell its gains above a price, for a premium.",
          "Possiedi il sottostante e vendi i guadagni sopra un prezzo, in cambio di un premio.",
          (("sell", 1, "call", 1, False),), held=1),
    Shape("collar", "Collar", "Collar",
          "You hold the underlying, buy a floor and pay for it with a ceiling.",
          "Possiedi il sottostante, compri un pavimento e lo paghi con un tetto.",
          (("buy", 1, "put", -1, False), ("sell", 1, "call", 1, False)), held=1),
    Shape("bull_spread", "Bull call spread", "Spread rialzista",
          "Gains if the price rises, up to a point; cheaper than a call alone.",
          "Guadagna se il prezzo sale, fino a un punto; costa meno di una call da sola.",
          (("buy", 1, "call", 0, False), ("sell", 1, "call", 1, False))),
    Shape("bear_spread", "Bear put spread", "Spread ribassista",
          "Gains if the price falls, up to a point; cheaper than a put alone.",
          "Guadagna se il prezzo scende, fino a un punto; costa meno di una put da sola.",
          (("buy", 1, "put", 0, False), ("sell", 1, "put", -1, False))),
    Shape("straddle", "Straddle", "Straddle",
          "Gains if the price moves a lot, whichever way.",
          "Guadagna se il prezzo si muove molto, in qualunque direzione.",
          (("buy", 1, "call", 0, False), ("buy", 1, "put", 0, False))),
    Shape("strangle", "Strangle", "Strangle",
          "Like a straddle, cheaper, but the price must move more.",
          "Come uno straddle, costa meno, ma il prezzo deve muoversi di più.",
          (("buy", 1, "put", -1, False), ("buy", 1, "call", 1, False))),
    Shape("butterfly", "Butterfly", "Farfalla",
          "Gains if the price ends close to today's.",
          "Guadagna se il prezzo finisce vicino a quello di oggi.",
          (("buy", 1, "call", -1, False), ("sell", 2, "call", 0, False),
           ("buy", 1, "call", 1, False))),
    Shape("condor", "Condor", "Condor",
          "Like a butterfly, over a wider range and for less.",
          "Come una farfalla, su un intervallo più largo e con un guadagno minore.",
          (("buy", 1, "call", -2, False), ("sell", 1, "call", -1, False),
           ("sell", 1, "call", 1, False), ("buy", 1, "call", 2, False))),
    Shape("iron_condor", "Iron condor", "Iron condor",
          "You receive a premium and keep it if the price stays in a range.",
          "Ricevi un premio e lo tieni se il prezzo resta in un intervallo.",
          (("buy", 1, "put", -2, False), ("sell", 1, "put", -1, False),
           ("sell", 1, "call", 1, False), ("buy", 1, "call", 2, False))),
    Shape("calendar", "Calendar spread", "Spread di calendario",
          "You sell a near option and buy a later one: gains if the price stays still.",
          "Vendi un'opzione vicina e ne compri una più lontana: guadagna se il prezzo sta fermo.",
          (("sell", 1, "call", 0, False), ("buy", 1, "call", 0, True))),
)  # fmt: skip
"""The ready shapes, from the simplest."""


def shapes_for(parameters: Mapping[str, object]) -> tuple[Shape, ...]:
    """Return the shapes a config can hold: on a futures price, those without the underlying."""
    model = parameters.get("model")
    futures = isinstance(model, Mapping) and model.get("name") == "black76"
    return tuple(shape for shape in SHAPES if not (futures and shape.held))


def shape_legs(
    key: str, *, width: float, days: int, far_days: int, options: float, contract_size: float
) -> tuple[list[dict[str, object]], float]:
    """Return a shape's ``legs`` and ``units_held``.

    Parameters
    ----------
    key
        The shape's.
    width
        How far each step of the strikes is from today's price: 0.05 is 5 %.
    days, far_days
        Days to the expiry, and to the later one (used by the calendar spread).
    options
        How many of the shape.
    contract_size
        Units of the underlying behind one option: what a covered call holds.
    """
    shape = next((s for s in SHAPES if s.key == key), None)
    if shape is None:
        raise ValidationError(f"unknown shape {key!r}")
    far = max((abs(steps) for _, _, _, steps, _ in shape.legs), default=0)
    if shape.uses_width and not 0.0 < width * far < 1.0:
        raise ValidationError(f"the width must be above 0 and below {1 / far:.0%}")
    if options <= 0.0:
        raise ValidationError("the number of options must be above zero")
    if days < 1 or (shape.uses_far and far_days <= days):
        raise ValidationError("the later options must end after the near ones")
    legs: list[dict[str, object]] = [
        {
            "side": side,
            "quantity": _tidy(count * options),
            "type": kind,
            "strike": {"as": "percent", "value": _tidy(1.0 + steps * width)},
            "expiry": {"as": "days", "days": far_days if later else days},
        }
        for side, count, kind, steps, later in shape.legs
    ]
    return legs, float(_tidy(shape.held * options * contract_size))


def reversed_legs(
    legs: Sequence[object], units_held: object
) -> tuple[list[object], float | int | object]:
    """Return the legs with every side turned over, and the units held with the other sign."""
    turned = {"buy": "sell", "sell": "buy"}
    out = []
    for leg in copy.deepcopy(list(legs)):
        if isinstance(leg, dict) and leg.get("side") in turned:
            leg["side"] = turned[str(leg["side"])]
        out.append(leg)
    if type(units_held) in (int, float) and units_held:
        return out, -units_held  # type: ignore[operator]
    return out, units_held


def _tidy(value: float) -> float | int:
    """Return a number without the last digits of its sum, whole when it is."""
    rounded = round(float(value), _DIGITS)
    return int(rounded) if rounded.is_integer() else rounded


# ------------------------------------------------------------------------------ conversions
def converted(
    parameters: Mapping[str, object], place: int, key: str, how: str
) -> dict[str, object] | None:
    """Return a leg's ``strike``, ``expiry`` or ``volatility`` written ``how``, the same leg.

    ``None`` when it cannot be worked out (a half-typed leg, a delta under Heston): the caller
    then leaves the new way empty for the user to fill.

    Parameters
    ----------
    parameters
        The config's ``[parameters]``.
    place
        The leg's place in ``legs``, from zero.
    key
        ``strike``, ``expiry`` or ``volatility``.
    how
        The new ``as``.
    """
    if key == "expiry":
        return _converted_expiry(parameters, place, how)
    try:
        lab = _alone(parameters, place)
    except (QrlabError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None
    leg, held = lab.legs[0], lab.strategy.legs[0]
    market = leg_market(held, lab.market, lab.market.valuation_date, lab.market.spot)
    contract = replace(held.contract, style=ExerciseStyle.EUROPEAN)
    if key == "strike":
        if how == "price":
            return {"as": how, "value": _tidy(contract.strike)}
        if how == "percent":
            return {"as": how, "value": _tidy(contract.strike / lab.market.spot)}
        if how == "delta" and lab.model != "heston":
            delta = abs(ClosedForm(futures=lab.futures).measures(contract, market).delta)
            return {"as": how, "value": round(delta, _DIGITS)} if 0.0 < delta < 1.0 else None
        return None
    if key == "volatility" and lab.model != "heston":
        if how == "typed":
            return {"as": how, "value": _tidy(leg.volatility)}
        if how == "price":
            price = ClosedForm(futures=lab.futures).price(contract, market)
            return {"as": how, "value": _tidy(price)} if price > 0.0 else None
    return None


def _alone(parameters: Mapping[str, object], place: int) -> lab_module.Lab:
    """Return the lab of one leg by itself: the other legs may be half typed."""
    legs = parameters["legs"]
    if not isinstance(legs, list):
        raise ValidationError("legs must be a list")
    only = {k: v for k, v in legs[place].items() if k != "style"}
    changed = dict(parameters) | {
        "legs": [only], "units_held": 0, "method": {"name": "closed_form"},
        "what_if": {"spot_moves": [0.0], "volatility_moves": [0.0], "dates": 2,
                    "chart_range": 0.5},
    }  # fmt: skip
    changed.pop("simulation", None)
    return lab_module.parse(changed)


def _converted_expiry(
    parameters: Mapping[str, object], place: int, how: str
) -> dict[str, object] | None:
    legs, today = parameters.get("legs"), parameters.get("valuation_date")
    leg = legs[place] if isinstance(legs, list) and place < len(legs) else None
    expiry = leg.get("expiry") if isinstance(leg, Mapping) else None
    if not isinstance(expiry, Mapping) or type(today) is not date:
        return None
    days, end = expiry.get("days"), expiry.get("date")
    if how == "date" and type(days) is int and 0 < days < 100_000:
        return {"as": how, "date": today + timedelta(days=days)}
    if how == "days" and type(end) is date and end > today:
        return {"as": how, "days": (end - today).days}
    return None


# ------------------------------------------------------------------------------ live figures
@dataclass(frozen=True)
class Preview:
    """A strategy's tables, as the run writes them."""

    legs: pd.DataFrame
    summary: pd.DataFrame
    break_evens: pd.DataFrame
    profile: pd.DataFrame
    what_if_volatility: pd.DataFrame
    what_if_time: pd.DataFrame
    spot: float
    currency: str


def is_instant(parameters: Mapping[str, object]) -> bool:
    """Return whether the figures can follow the typing: a formula, and not Heston's."""
    method, model = parameters.get("method"), parameters.get("model")
    return (
        isinstance(method, Mapping)
        and method.get("name") == "closed_form"
        and isinstance(model, Mapping)
        and model.get("name") != "heston"
    )


def preview(parameters: Mapping[str, object]) -> Preview:
    """Return the tables of a config's ``[parameters]``, by the run's own functions.

    Raises
    ------
    ValidationError
        What the run would refuse, with its reason.
    """
    schema = KINDS[KIND].schema
    assert schema is not None  # options_lab has one
    check_parameters(schema, parameters)
    lab = lab_module.parse(parameters)
    return Preview(
        legs=lab_module.legs_table(lab),
        summary=lab_module.summary_table(lab),
        break_evens=lab_module.break_evens_table(lab),
        profile=lab_module.profile_table(lab),
        what_if_volatility=lab_module.what_if_volatility(lab),
        what_if_time=lab_module.what_if_time(lab),
        spot=lab.market.spot,
        currency=str(parameters["currency"]),
    )


_REASONS: tuple[tuple[str, str, str], ...] = (
    (r"American exercise needs", "to exercise at any time, choose a tree or the grid as method",
     "per esercitare in ogni momento, scegli come metodo un albero o la griglia"),
    (r"tree or a grid values options with", "trees and the grid work with Black-Scholes only",
     "gli alberi e la griglia funzionano solo con Black-Scholes"),
    (r"a strike by delta uses", "under Heston, give the strike as a price or a percentage",
     "con Heston, indica lo strike come prezzo o come percentuale"),
    (r"no volatility of its own", "under Heston an option has no volatility of its own",
     "con Heston un'opzione non ha una volatilità sua"),
    (r"needs a strike given as", "with a volatility from a price, give the strike as a price or "
     "a percentage", "con la volatilità ricavata da un prezzo, indica lo strike come prezzo o come "
     "percentuale"),
    (r"price of a european option only", "a volatility is found from a price only for an option "
     "exercised at expiry", "la volatilità si ricava da un prezzo solo per un'opzione "
     "esercitabile a scadenza"),
    (r"no strike gives a delta", "no strike gives that delta: try a smaller one",
     "nessuno strike dà quel delta: provane uno più piccolo"),
    (r"must be after the valuation date", "the expiry must be after today",
     "la scadenza deve essere dopo oggi"),
    (r"cannot hold", "on a futures price, the units held must be 0",
     "su un prezzo futures, le unità possedute devono essere 0"),
    (r"carries no dividends", "a futures price carries no dividends: switch them off",
     "un prezzo futures non paga dividendi: spegnili"),
    (r"cash dividends are refused", "Heston takes a dividend yield, not amounts at dates",
     "Heston accetta un rendimento da dividendi, non importi in date"),
    (r"leaves an option with no|with no volatility", "a move of the volatility would bring it to "
     "zero: make it smaller", "un movimento della volatilità la porterebbe a zero: riducilo"),
    (r"simulation", "the check on random paths needs options exercised at expiry, a fixed "
     "volatility and an even number of mirrored paths", "la verifica su percorsi casuali richiede "
     "opzioni esercitabili a scadenza, una volatilità fissa e un numero pari di percorsi "
     "speculari"),
    (r"no volatility (gives|reproduces)|no volatility|price .*(below|above|bound)",
     "no volatility gives that price", "nessuna volatilità dà quel prezzo"),
)  # fmt: skip
_LEG = re.compile(r"^leg_(\d+): ")


def reason(message: str, language: str) -> str:
    """Return why a strategy cannot be valued, in plain words.

    A message this function does not know is returned as it is: it is never hidden.
    """
    leg = _LEG.match(message)
    text = message if leg is None else message[leg.end() :]
    for pattern, en, it in _REASONS:
        if re.search(pattern, text):
            text = it if language == "it" else en
            break
    if leg is None:
        return text[:1].upper() + text[1:]
    return f"{'Opzione' if language == 'it' else 'Option'} {leg.group(1)}: {text}"
