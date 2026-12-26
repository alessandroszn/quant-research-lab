"""What an analysis is about to do, read from its settings before it runs (design note 22.10a).

The app shows these lines next to the settings while they are typed: how many portfolios, which
months the chosen blocks share, how much money goes in, what a file of returns holds. They are
counts and sums of what is typed, never a result: nothing is estimated or simulated here. A
setting that is missing or wrong gives no line; the schema's check says what is wrong.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from qrlab.blocks import CATALOGUE
from qrlab.core.errors import QrlabError
from qrlab.data.provenance import Provenance
from qrlab.experiments.guided import BLOCK_KINDS
from qrlab.experiments.kinds._frames import read_returns
from qrlab.experiments.kinds.backtest_lab import GRID_KEYS, grid_settings, outline
from qrlab.experiments.labels import Unit, format_value

__all__ = ["FileFacts", "RunFact", "file_facts", "run_facts", "unused_settings"]

_FORMAT_KEYS = ("date_column", "date_format", "delimiter", "decimal_separator")
_SIDECAR = ".provenance.json"


@dataclass(frozen=True)
class RunFact:
    """One line: what it counts and the value, in both languages; a ``warning`` asks for care."""

    en: str
    it: str
    value_en: str
    value_it: str
    warning: bool = False

    def label(self, language: str) -> str:
        """Return what the line is about, in ``language``."""
        return self.it if language == "it" else self.en

    def value(self, language: str) -> str:
        """Return the line's value, in ``language``."""
        return self.value_it if language == "it" else self.value_en


@dataclass(frozen=True)
class FileFacts:
    """What is known of an input file without running anything."""

    name: str
    found: bool
    downloaded: date | None = None  # a file of the raw store: when it was fetched
    columns: tuple[str, ...] = ()  # a file of returns: its assets
    first: date | None = None
    last: date | None = None
    rows: int = 0


# ------------------------------------------------------------------------------ files
def file_facts(path: Path, returns_format: object = None) -> FileFacts:
    """Return what is known of a file: when it was downloaded, or what returns it holds.

    ``returns_format`` is the config's own table; a file it does not fit gives only its name.
    """
    path = Path(path)
    if not path.is_file():
        return FileFacts(path.name, found=False)
    sidecar = path.with_name(path.name + _SIDECAR)
    if sidecar.is_file():
        try:
            provenance = Provenance.from_json(sidecar.read_text(encoding="utf-8"))
        except (QrlabError, ValueError, KeyError, TypeError, OSError):
            return FileFacts(path.name, found=True)
        return FileFacts(path.name, found=True, downloaded=provenance.retrieved_at.date())
    if isinstance(returns_format, Mapping):
        fmt = {k: returns_format.get(k) for k in _FORMAT_KEYS}
        if all(isinstance(v, str) and v for v in fmt.values()):
            return _returns_facts(path, {k: str(v) for k, v in fmt.items()})
    return FileFacts(path.name, found=True)


def _returns_facts(path: Path, fmt: Mapping[str, str]) -> FileFacts:
    try:
        frame = read_returns(path.read_bytes(), fmt)
    except (QrlabError, ValueError, KeyError, TypeError, OSError):  # not in this format
        return FileFacts(path.name, found=True)
    columns = tuple(str(c) for c in frame.columns)
    if frame.empty or frame.index.hasnans:
        return FileFacts(path.name, found=True, columns=columns)
    first, last = pd.Timestamp(frame.index.min()), pd.Timestamp(frame.index.max())
    return FileFacts(path.name, found=True, columns=columns, first=first.date(), last=last.date(),
                     rows=len(frame))  # fmt: skip


def unused_settings(
    kind: str, parameters: Mapping[str, object], keys: tuple[str, ...]
) -> frozenset[str]:
    """Return the settings of the table at ``keys`` that mean nothing for what is chosen.

    The backtest lab's grid has some, the numbers its strategy's rule does not use; and
    ``option_pricing``'s grid, where only Heston's method takes the variance and the scheme, and
    its Monte Carlo, where only Heston's American contracts take the dates of exercise.
    """
    if kind == "option_pricing" and keys == ("grid",):
        heston = parameters.get("method") != "crank_nicolson"
        return frozenset() if heston else frozenset({"variance_steps", "scheme"})
    if kind == "option_pricing" and keys == ("monte_carlo",):
        contracts = parameters.get("contracts")
        early = parameters.get("model") == "heston" and any(
            isinstance(item, Mapping) and item.get("style") == "american"
            for item in (contracts if isinstance(contracts, list) else [])
        )
        return frozenset() if early else frozenset({"american"})
    if kind != "backtest_lab" or keys != ("validation", "grid"):
        return frozenset()
    strategies, validation = parameters.get("strategies"), parameters.get("validation")
    grid = validation.get("grid") if isinstance(validation, Mapping) else None
    name = grid.get("strategy") if isinstance(grid, Mapping) else None
    chosen = strategies.get(name) if isinstance(strategies, Mapping) else None
    rule = chosen.get("rule") if isinstance(chosen, Mapping) else None
    return GRID_KEYS - grid_settings(rule) if isinstance(rule, str) and rule else frozenset()


# ------------------------------------------------------------------------------ the lines
def run_facts(
    kind: str, parameters: Mapping[str, object], files: Mapping[str, FileFacts] | None = None
) -> tuple[RunFact, ...]:
    """Return the lines for a config's ``[parameters]``; ``files`` are its inputs' facts."""
    facts: list[RunFact] = []
    if kind in BLOCK_KINDS:
        facts += _blocks(parameters)
    maker = _OF_KIND.get(kind)
    if maker is not None:
        facts += maker(parameters, files or {})
    return tuple(facts)


def _count(en: str, it: str, number: int) -> RunFact:
    return RunFact(en, it, format_value(number, Unit.COUNT, "en"),
                   format_value(number, Unit.COUNT, "it"))  # fmt: skip


def _money(en: str, it: str, amount: float) -> RunFact:
    return RunFact(en, it, format_value(amount, Unit.MONEY, "en"),
                   format_value(amount, Unit.MONEY, "it"))  # fmt: skip


def _whole(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _size(value: object) -> int:
    return len(value) if isinstance(value, list | Mapping) else 0


def _month(text: str, language: str) -> str:
    """Return ``2004-10`` as ``10/2004`` in Italian; a year stays a year."""
    year, _, month = text.partition("-")
    return f"{month}/{year}" if month and language == "it" else text


def _blocks(p: Mapping[str, object]) -> list[RunFact]:
    """Say from when the chosen blocks all have data, and which block decides it."""
    chosen = p.get("blocks")
    names = [x for x in chosen if x in CATALOGUE] if isinstance(chosen, list) else []
    if not names:
        return []
    last = max(names, key=lambda x: CATALOGUE[x].first_month)
    month = CATALOGUE[last].first_month
    facts = [_count("Building blocks", "Mattoni", len(names))]
    facts.append(RunFact("All have data since", "Tutti hanno dati dal",
                         _month(month, "en"), _month(month, "it")))  # fmt: skip
    if len(names) > 1 and any(CATALOGUE[x].first_month < month for x in names):
        block = CATALOGUE[last]
        facts.append(RunFact("The youngest one", "Il più giovane", block.name_en, block.name_it))
    asked = _first_day(p)
    if asked is not None and asked.isoformat()[: len(month)] < month:
        facts.append(
            RunFact("The period asked starts before", "Il periodo chiesto inizia prima",
                    asked.isoformat()[:7], _month(asked.isoformat()[:7], "it"), warning=True)
        )  # fmt: skip
    return facts


def _first_day(p: Mapping[str, object]) -> date | None:
    """Return the first day of history a config asks for, wherever its kind writes it."""
    places: list[object] = [p.get("window_start")]
    for table in ("assumptions", "history"):
        inner = p.get(table)
        if isinstance(inner, Mapping):
            places.append(inner.get("window_start"))
    if (
        "candidates" not in p or "reference" in p
    ):  # in a projection ``start`` is its own first day, not history's
        places.append(p.get("start"))
    return next((x for x in places if type(x) is date), None)


def _flows(flows: object) -> tuple[float, float]:
    """Return what a plan's flows pay in and take out, in today's money."""
    paid = taken = 0.0
    for flow in flows if isinstance(flows, list) else []:
        if not isinstance(flow, Mapping):
            continue
        amount, first, last = (_number(flow.get(k)) for k in ("amount", "first", "last"))
        if amount is None or first is None or last is None or last < first:
            continue
        total = amount * (last - first + 1)
        if flow.get("kind") == "contribution":
            paid += total
        elif flow.get("kind") == "withdrawal":
            taken += total
    return paid, taken


def _plan(p: Mapping[str, object], _files: Mapping[str, FileFacts]) -> list[RunFact]:
    facts = []
    portfolios, paths = _size(p.get("candidates")), _whole(p.get("paths"))
    if portfolios:
        facts.append(_count("Portfolios", "Portafogli", portfolios))
    if paths is not None:
        facts.append(_count("Simulated futures in all", "Futuri simulati in tutto",
                            paths * max(portfolios, 1)))  # fmt: skip
    plan = p.get("plan")
    wealth = _number(plan.get("initial_wealth")) if isinstance(plan, Mapping) else None
    paid, taken = _flows(p.get("flows"))
    if wealth is not None and paid:
        facts.append(_money("You put in, with the start", "Versi in tutto, capitale compreso",
                            wealth + paid))  # fmt: skip
    if taken:
        facts.append(_money("You take out", "Prelevi in tutto", taken))
    return facts


def _returns(p: Mapping[str, object], files: Mapping[str, FileFacts]) -> list[RunFact]:
    found = files.get("returns")
    if found is None or not found.columns:
        return []
    facts = [_count("Assets in the file", "Attivi nel file", len(found.columns))]
    if found.first is not None and found.last is not None:
        en = f"{found.first.isoformat()} \N{EN DASH} {found.last.isoformat()}"
        it = f"{found.first:%d/%m/%Y} \N{EN DASH} {found.last:%d/%m/%Y}"
        facts.append(RunFact("Its dates", "Le sue date", en, it))
        facts.append(_count("Returns of each", "Rendimenti di ognuno", found.rows))
    strategy = p.get("strategy")
    if isinstance(strategy, Mapping) and found.rows:
        learn = _whole(strategy.get("min_train"))
        learn = _whole(strategy.get("lookback")) if learn is None else learn
        if learn is not None:
            facts.append(
                RunFact("Only to learn from", "Solo per imparare", f"{learn} of {found.rows}",
                        f"{learn} su {found.rows}", warning=learn >= found.rows)
            )  # fmt: skip
    return facts


def _strategies(p: Mapping[str, object], _files: Mapping[str, FileFacts]) -> list[RunFact]:
    """Count what a backtest lab is about to run; nothing until its settings are valid."""
    try:
        found = outline(p)
    except (QrlabError, ValueError, KeyError, TypeError, AttributeError):  # half typed
        return []
    number = str(found.strategies)
    facts = [
        RunFact("Strategies", "Strategie", f"{number} and a benchmark", f"{number} e un benchmark")
        if found.benchmark
        else _count("Strategies", "Strategie", found.strategies)
    ]
    facts.append(_count("Trials it counts as", "Prove che conta", found.trials))
    facts.append(
        _count("Months only to learn from", "Mesi solo per imparare", found.learning_months)
    )
    return facts


def _options(p: Mapping[str, object], _files: Mapping[str, FileFacts]) -> list[RunFact]:
    contracts, today = p.get("contracts"), p.get("valuation_date")
    if not isinstance(contracts, list) or not contracts:
        return []
    facts = [_count("Options", "Opzioni", len(contracts))]
    if type(today) is date:
        ends = [c.get("expiry") for c in contracts if isinstance(c, Mapping)]
        facts += _days_to_expiry([(e - today).days for e in ends if type(e) is date])
    return facts


def _strategy(p: Mapping[str, object], _files: Mapping[str, FileFacts]) -> list[RunFact]:
    """Return how many options are held and the days to each expiry, whatever is typed so far."""
    legs, today = p.get("legs"), p.get("valuation_date")
    if not isinstance(legs, list) or not legs:
        return []
    facts = [_count("Options", "Opzioni", len(legs))]
    days = []
    for leg in legs:
        expiry = leg.get("expiry") if isinstance(leg, Mapping) else None
        if not isinstance(expiry, Mapping):
            continue
        typed, end = expiry.get("days"), expiry.get("date")
        if type(typed) is int:
            days.append(typed)
        elif type(end) is date and type(today) is date:
            days.append((end - today).days)
    return facts + _days_to_expiry(days)


def _days_to_expiry(days: list[int]) -> list[RunFact]:
    if not days:
        return []
    first, last = min(days), max(days)
    text = str(first) if first == last else f"{first} \N{EN DASH} {last}"
    return [RunFact("Days to expiry", "Giorni alla scadenza", text, text, warning=first <= 0)]


def _hedges(p: Mapping[str, object], _files: Mapping[str, FileFacts]) -> list[RunFact]:
    dates = _size(p.get("rebalance_every"))
    hedges = _size(p.get("hedge_volatilities")) * dates
    compare = p.get("compare")
    if isinstance(compare, Mapping):  # 21.5: the other hedgers, at every frequency or one each
        every = bool(compare.get("leland")) + bool(compare.get("second_option"))
        hedges += dates * (every + _size(compare.get("heston_deltas")))
        hedges += _size(compare.get("risk_aversions")) + _size(compare.get("fixed_bands"))
    return [_count("Hedges compared", "Coperture a confronto", hedges)] if hedges else []


_OF_KIND: Mapping[str, Callable[[Mapping[str, object], Mapping[str, FileFacts]], list[RunFact]]] = {
    "future_lab": _plan,
    "projection": _plan,
    "backtest": _returns,
    "backtest_lab": _strategies,
    "optimisation": _returns,
    "risk_report": _returns,
    "option_pricing": _options,
    "options_lab": _strategy,
    "vol_surface": _options,
    "hedging_lab": _hedges,
}
