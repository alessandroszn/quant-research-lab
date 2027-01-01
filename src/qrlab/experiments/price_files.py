"""The price files of a portfolio's folder (design note 22.20).

``portfolios/<name>/prices.toml`` says, for each fund, which downloaded files hold its prices,
which shipped layout reads them (:mod:`qrlab.data.price_layouts`) and in which currency. The
files are copied unchanged into ``portfolios/<name>/prices/``. Nothing there is ever overwritten
or deleted, so an older analysis keeps its files. A fund may have several files of the same
source: a newer one continues the older ones (:func:`qrlab.data.join_prices`).

:func:`fund_prices` says whether the files are enough: it looks at the days the portfolio is
valued on and at the funds held on each, exactly as an analysis will. Its comparison with the
prices paid is a check on the file, not on the trade.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import pandas as pd
import tomli_w

from qrlab.core.calendar import CONVENTIONAL_PERIODS_PER_YEAR, Frequency
from qrlab.core.errors import QrlabError, ValidationError
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.price_layouts import (
    RecognisedPrices,
    first_difference,
    join_prices,
    price_layouts,
    price_mapping_text,
    recognise_prices,
)
from qrlab.experiments._copies import store_copy
from qrlab.experiments.kinds._months import last_run, monthly_returns
from qrlab.experiments.kinds._portfolio_values import valuation_dates
from qrlab.experiments.portfolios import Rows, read_transactions
from qrlab.instruments.identifiers import Isin
from qrlab.lab.explain import MIN_MONTHS
from qrlab.portfolio.transactions import Transaction, TransactionKind

__all__ = [
    "ENOUGH_MONTHS",
    "FAR_FROM_PAID",
    "MAX_PRICE_AGE_DAYS",
    "MAX_PRICE_GAP_DAYS",
    "PRICES_FILE",
    "PRICES_FOLDER",
    "FundPrices",
    "PriceChoice",
    "PriceFile",
    "PriceFileError",
    "PriceInputs",
    "PriceProblem",
    "check_price_choices",
    "choose_prices",
    "daily_checks",
    "fund_prices",
    "known_price_sources",
    "price_inputs",
    "read_price_choices",
    "write_price_choices",
]

PRICES_FILE = "prices.toml"
PRICES_FOLDER = "prices"
MAX_PRICE_AGE_DAYS = 5
"""Oldest price a new analysis accepts: a long weekend, Easter's four days without a price."""
MAX_PRICE_GAP_DAYS = 14
"""Longest hole a new analysis leaves out, from one price to the next (design note 22.21): the
longest among the files first looked at was of 11 days."""
ENOUGH_MONTHS = MIN_MONTHS
"""Months of prices the question on today's funds needs."""
FAR_FROM_PAID = 0.05
"""Distance from the prices paid above which the file may be another fund's."""

_SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$")
_KEYS = {"layout", "currency", "name", "files"}
_FILE_KEYS = {"file", "sha256", "first", "last"}
_IN = (TransactionKind.BUY, TransactionKind.TRANSFER_IN)
_OUT = (TransactionKind.SELL, TransactionKind.TRANSFER_OUT)
_PRICED = (*_IN, *_OUT)


@dataclass(frozen=True)
class PriceFile:
    """One downloaded file: its path in the portfolio's folder and the days it covers.

    ``content`` holds the file until it is saved, and is ``None`` for one read back.
    """

    file: str
    sha256: str
    first: date
    last: date
    content: bytes | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class PriceChoice:
    """A fund's price files, all of one layout and one currency, the oldest first.

    ``name`` is what the newest file calls its fund, empty when it does not.
    """

    layout: str
    currency: str
    name: str
    files: tuple[PriceFile, ...]

    @property
    def source(self) -> str:
        """The name of the source whose layout reads the files."""
        return next((x.source for x in price_layouts() if x.key == self.layout), self.layout)


@dataclass(frozen=True)
class FundPrices:
    """One fund of a portfolio and what its files hold.

    ``days`` counts the days with a price and ``months`` the monthly returns in a row they give,
    after the last month without one, as the analysis counts them.
    ``paid_gap`` is the largest distance between a price paid and the file's on the same day, as
    a fraction of the file's, and ``paid_on`` its day; ``None`` when no trade can be compared.
    ``problem`` is ``""`` or why the portfolio cannot be valued with these prices: ``"none"`` (no
    file, for a fund that was held), ``"late"`` (they start after the fund was held), ``"old"``
    (they stop while it is still held), ``"gap"`` (a hole longer than
    :data:`MAX_PRICE_GAP_DAYS`), ``"flow"`` (money came in or went out inside a hole), or
    ``"ended"`` (every file ends before the first transaction); ``problem_day`` is the first such
    day. ``left_out`` counts the days in shorter holes, on which the portfolio is not valued.
    """

    isin: str
    name: str
    listed: bool
    choice: PriceChoice | None
    first: date | None = None
    last: date | None = None
    days: int = 0
    months: int = 0
    paid_gap: float | None = None
    paid_on: date | None = None
    problem: str = ""
    problem_day: date | None = None
    left_out: int = 0

    @property
    def enough_months(self) -> bool:
        """Whether there are months enough to say what today's funds depend on."""
        return self.months >= ENOUGH_MONTHS

    @property
    def far_from_paid(self) -> bool:
        """Whether the prices are far from those paid: perhaps another fund's file."""
        return self.paid_gap is not None and self.paid_gap > FAR_FROM_PAID


@dataclass(frozen=True)
class PriceProblem:
    """Why a saved file cannot be used.

    ``reason`` is ``"missing"`` or ``"changed"`` (the file in the folder), ``"layout"`` (this
    version does not read it) or ``"no_fund"`` (the fund is not in the instruments).
    """

    isin: str
    reason: str


class PriceFileError(ValidationError):
    """Why a downloaded file cannot be a fund's prices.

    ``reason`` is ``"unknown"`` (no layout reads it), ``"isin"`` (it is another fund's),
    ``"currency"`` (not the one the fund was bought in), ``"source"`` (the fund has files of
    another source), ``"known"`` (already chosen), ``"apart"`` (it shares no day with the files
    chosen) or ``"differs"``; ``facts`` hold what a message needs.
    """

    def __init__(self, reason: str, text: str, **facts: object) -> None:
        """Keep the reason and its facts next to the message."""
        super().__init__(text)
        self.reason = reason
        self.facts = facts


@dataclass(frozen=True)
class PriceInputs:
    """What an analysis needs: the main file and its mapping, and the others by key."""

    main: tuple[Path, Path] | None
    files: Mapping[str, Path]
    mappings: Mapping[str, Path]


def known_price_sources() -> tuple[str, ...]:
    """Return the sources whose price files are recognised, sorted by name."""
    return tuple(sorted({layout.source for layout in price_layouts()}, key=str.casefold))


def daily_checks(example: str) -> str:
    """Return the example's thresholds (TOML) for a portfolio valued on daily prices.

    The example annualises the volatility from monthly returns. The files recognised here hold
    daily prices, and a report refuses twelve periods a year on them. Nothing else changes.
    """
    head, mark, rest = example.partition("[risk.volatility]")
    old = f"periods_per_year = {CONVENTIONAL_PERIODS_PER_YEAR[Frequency.MONTHLY]} "
    section, end, others = rest.partition("\n[")
    if section.count(old) != 1:
        raise ValidationError(f"[risk.volatility] has no {old.strip()!r} to change")
    new = f"periods_per_year = {CONVENTIONAL_PERIODS_PER_YEAR[Frequency.DAILY]} "
    return head + mark + section.replace(old, new) + end + others


# --------------------------------------------------------------------------------- reading
@lru_cache(maxsize=256)
def _recognised(sha256: str, content: bytes) -> tuple[RecognisedPrices, ...]:
    """Return what a file holds; the same file is read once."""
    return recognise_prices(content)


def _content(folder: Path, item: PriceFile) -> bytes:
    return (Path(folder) / item.file).read_bytes() if item.content is None else item.content


def _prices(folder: Path, choice: PriceChoice) -> pd.Series:
    """Return a choice's prices, its files joined."""
    parts = []
    for item in choice.files:
        content = _content(folder, item)
        wanted = (choice.layout, choice.currency)
        for found in _recognised(hashlib.sha256(content).hexdigest(), content):
            if (found.layout.key, found.currency.code) == wanted:
                parts.append(found.prices)
    return join_prices(parts)


def _bought_in(isin: str, fund: Mapping[str, str], transactions: Rows) -> set[str]:
    """Return the currencies a fund was traded in, or its own when it never was."""
    kinds = {kind.value for kind in _PRICED}
    traded = {
        row["price_currency"]
        for row in transactions
        if row["isin"] == isin and row["kind"] in kinds and row["price_currency"]
    }
    return traded or {fund["currency"]}


# -------------------------------------------------------------------------------- choosing
def choose_prices(
    path: Path,
    fund: Mapping[str, str],
    transactions: Rows,
    *,
    folder: Path,
    chosen: PriceChoice | None = None,
) -> PriceChoice:
    """Recognise a downloaded file as ``fund``'s prices and add it to those ``chosen``.

    Nothing is written.

    Parameters
    ----------
    path
        The downloaded file.
    fund
        The fund's row in the instruments.
    transactions
        The portfolio's rows: the fund's trades say the currency the prices must be in.
    folder
        The portfolio's folder, where the files already chosen are.
    chosen
        The fund's files so far, if any.

    Raises
    ------
    PriceFileError
        When the file is not recognised, is another fund's or in another currency, or does not
        continue the files chosen.
    """
    source = Path(path)
    isin = Isin(fund["isin"]).code
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        found = _recognised(digest, content)
    except ParseError as exc:
        raise PriceFileError("unknown", str(exc), error=str(exc)) from exc
    if wrong := next((f.isin for f in found if f.isin and f.isin != isin), None):
        raise PriceFileError("isin", f"the file is of {wrong}, not of {isin}",
                             stated=wrong, name=found[0].name)  # fmt: skip
    wanted = _bought_in(isin, fund, transactions)
    fits = [f for f in found if f.currency.code in wanted]
    if not fits:
        has = ", ".join(sorted(f.currency.code for f in found))
        need = ", ".join(sorted(wanted))
        raise PriceFileError(
            "currency", f"the file is in {has}, the fund was bought in {need}", has=has, need=need
        )
    read = fits[0]
    prices = read.prices
    first, last = prices.index[0].date(), prices.index[-1].date()
    suffix = source.suffix.lower()
    item = PriceFile(
        file=f"{PRICES_FOLDER}/{isin}-{last.isoformat()}"
        f"{suffix if _SUFFIX.match(suffix) else ''}",
        sha256=digest, first=first, last=last, content=content,
    )  # fmt: skip
    new = PriceChoice(read.layout.key, read.currency.code, read.name, (item,))
    return new if chosen is None else _continued(folder, chosen, new, prices)


def _continued(
    folder: Path, chosen: PriceChoice, new: PriceChoice, prices: pd.Series
) -> PriceChoice:
    """Return the files chosen with a new one of the same source added."""
    (item,) = new.files
    if (chosen.layout, chosen.currency) != (new.layout, new.currency):
        raise PriceFileError(
            "source", f"the fund has files of {chosen.source}: remove them first",
            old=chosen.source, new=new.source,
        )  # fmt: skip
    if any(f.sha256 == item.sha256 for f in chosen.files):
        raise PriceFileError("known", "this file is already chosen")
    before = _prices(folder, chosen)
    if before.index.intersection(prices.index).empty:
        raise PriceFileError(
            "apart", "the new file shares no day with those chosen",
            old_first=before.index[0].date(), old_last=before.index[-1].date(),
            new_first=item.first, new_last=item.last,
        )  # fmt: skip
    day = first_difference(before, prices)
    if day is not None:
        old, now = float(before[day]), float(prices[day])
        raise PriceFileError(
            "differs", f"the price files differ on {day.date()}: {old:g} and {now:g}",
            day=day.date(), old=old, new=now,
        )  # fmt: skip
    files = tuple(sorted((*chosen.files, item), key=lambda f: (f.first, f.last)))
    newest = max(files, key=lambda f: f.last)
    return replace(chosen, files=files, name=new.name if newest == item else chosen.name)


# ------------------------------------------------------------------------------ the folder
def read_price_choices(folder: Path) -> dict[str, PriceChoice]:
    """Return the folder's choices by ISIN (none without the file).

    Raises
    ------
    ValidationError
        For a file that :func:`write_price_choices` would not write.
    """
    path = Path(folder) / PRICES_FILE
    if not path.is_file():
        return {}
    out = {}
    for code, raw in tomllib.loads(path.read_text(encoding="utf-8")).items():
        if not isinstance(raw, dict) or set(raw) != _KEYS or not raw["files"]:
            raise ValidationError(f"{PRICES_FILE}: [{code}] needs exactly {sorted(_KEYS)}")
        out[Isin(code).code] = PriceChoice(
            layout=str(raw["layout"]),
            currency=Currency(str(raw["currency"])).code,
            name=str(raw["name"]),
            files=tuple(_file(code, item) for item in raw["files"]),
        )
    return out


def _file(code: str, raw: object) -> PriceFile:
    if not isinstance(raw, dict) or set(raw) != _FILE_KEYS:
        raise ValidationError(f"{PRICES_FILE}: a file of {code} needs {sorted(_FILE_KEYS)}")
    file = str(raw["file"])
    parts = file.split("/")
    # A backslash is a folder on Windows and part of a name elsewhere: refused everywhere.
    name = PureWindowsPath(parts[-1]).name
    if len(parts) != 2 or parts[0] != PRICES_FOLDER or parts[1] != name:
        raise ValidationError(f"{PRICES_FILE}: [{code}] file must be in {PRICES_FOLDER}/")
    if type(raw["first"]) is not date or type(raw["last"]) is not date:
        raise ValidationError(f"{PRICES_FILE}: [{code}] first and last must be dates")
    return PriceFile(file, str(raw["sha256"]), raw["first"], raw["last"])


def write_price_choices(folder: Path, choices: Mapping[str, PriceChoice]) -> None:
    """Copy the new files into the folder, unchanged, then write the choices.

    Without choices ``prices.toml`` is removed; the price files stay.
    """
    base = Path(folder)
    path = base / PRICES_FILE
    if not choices:
        path.unlink(missing_ok=True)
        return
    base.mkdir(parents=True, exist_ok=True)
    table: dict[str, object] = {}
    for isin, choice in sorted(choices.items()):
        files = []
        for item in choice.files:
            file = item.file
            if item.content is not None:
                stored = store_copy(base / PRICES_FOLDER, Path(file).name, item.content)
                file = f"{PRICES_FOLDER}/{stored.name}"
            files.append(
                {"file": file, "sha256": item.sha256, "first": item.first, "last": item.last}
            )
        table[isin] = {
            "layout": choice.layout, "currency": choice.currency, "name": choice.name,
            "files": files,
        }  # fmt: skip
    path.write_text(tomli_w.dumps(table), encoding="utf-8", newline="\n")


def check_price_choices(
    folder: Path, instruments: Rows, choices: Mapping[str, PriceChoice]
) -> PriceProblem | None:
    """Return the first reason why the files cannot be used, or ``None``."""
    layouts = {layout.key for layout in price_layouts()}
    listed = {row["isin"] for row in instruments}
    for isin, choice in choices.items():
        if isin not in listed:
            return PriceProblem(isin, "no_fund")
        if choice.layout not in layouts:
            return PriceProblem(isin, "layout")
        for item in choice.files:
            if item.content is not None:
                continue
            path = Path(folder) / item.file
            if not path.is_file():
                return PriceProblem(isin, "missing")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item.sha256:
                return PriceProblem(isin, "changed")
    return None


def price_inputs(folder: Path, choices: Mapping[str, PriceChoice]) -> PriceInputs:
    """Return what an analysis needs for the saved ``choices``.

    The mapping of each fund's files is written next to them, so that a later version of the
    program does not change how an existing analysis reads them.
    """
    base = Path(folder)
    layouts = {layout.key: layout for layout in price_layouts()}
    given: list[tuple[str, Path, Path]] = []
    for isin, choice in sorted(choices.items()):
        text = price_mapping_text(
            layouts[choice.layout], isin=isin, currency=Currency(choice.currency)
        )
        mapping = store_copy(base / PRICES_FOLDER, f"{isin}.toml", text.encode("utf-8"))
        for number, item in enumerate(choice.files, start=1):
            key = isin if number == 1 else f"{isin}_{number}"
            given.append((key, base / item.file, mapping))
    if not given:
        return PriceInputs(None, {}, {})
    (_, file, mapping), others = given[0], given[1:]
    return PriceInputs(
        (file, mapping), {key: f for key, f, _ in others}, {key: m for key, _, m in others}
    )


# ------------------------------------------------------------------------- are they enough?
def fund_prices(
    folder: Path,
    transactions: Rows,
    instruments: Rows,
    choices: Mapping[str, PriceChoice],
    *,
    now: Callable[[], datetime],
) -> list[FundPrices]:
    """Return the portfolio's funds with what their files hold, then the files without a fund.

    While the tables hold a mistake, the funds held on each day are not known: then no
    ``problem`` is looked for, and no price paid is compared.
    """
    funds = [f for f in instruments if f["isin"]]
    known = {f["isin"] for f in funds}
    rows = [FundPrices(f["isin"], f["name"], True, choices.get(f["isin"])) for f in funds]
    rows += [FundPrices(i, "", False, c) for i, c in sorted(choices.items()) if i not in known]
    series: dict[str, pd.Series] = {}
    for row in rows:
        if row.choice is not None:
            try:
                series[row.isin] = _prices(folder, row.choice)
            except (QrlabError, OSError):
                continue  # check_price_choices says why
    try:
        trades = read_transactions(transactions, instruments, now=now)
    except QrlabError:
        trades = []
    held = _Held(trades, series) if trades and series else None
    return [_looked_at(row, series.get(row.isin), trades, held) for row in rows]


def _looked_at(
    row: FundPrices,
    prices: pd.Series | None,
    trades: Sequence[Transaction],
    held: _Held | None,
) -> FundPrices:
    out = row
    if prices is not None:
        days = [d.date() for d in prices.index]
        gap, on = _paid_gap(row.isin, prices, trades)
        months = last_run(monthly_returns(prices, max_age_days=MAX_PRICE_AGE_DAYS).notna())
        out = replace(
            row, first=days[0], last=days[-1], days=len(days), months=len(months), paid_gap=gap,
            paid_on=on,
        )  # fmt: skip
    if held is None or (row.choice is not None and prices is None):
        return out
    problem, day, left_out = held.problem(row.isin)
    return replace(out, problem=problem, problem_day=day, left_out=left_out)


def _paid_gap(
    isin: str, prices: pd.Series, trades: Sequence[Transaction]
) -> tuple[float | None, date | None]:
    """Return the largest distance of the prices paid from the file's on the same day."""
    worst: tuple[float | None, date | None] = (None, None)
    for t in trades:
        if t.isin is None or t.isin.code != isin or t.kind not in _PRICED or t.price is None:
            continue
        day = pd.Timestamp(t.trade_date)
        if day not in prices.index:
            continue
        gap = abs(float(t.price.amount) / float(prices[day]) - 1.0)
        if worst[0] is None or gap > worst[0]:
            worst = (gap, t.trade_date)
    return worst


class _Held:
    """The days a portfolio is valued on, and which funds it holds on each."""

    def __init__(self, trades: Sequence[Transaction], series: Mapping[str, pd.Series]) -> None:
        self.days = {isin: [d.date() for d in s.index] for isin, s in series.items()}
        flows = {t.trade_date for t in trades if t.kind.is_external_flow}
        self.flows = flows
        first = min(t.trade_date for t in trades)
        try:
            self.dates = valuation_dates(
                {d for days in self.days.values() for d in days}, flows, first=first
            )
            self.ended = None
        except ValidationError:  # every price is before the first transaction: no value at all
            self.dates = sorted(flows or {first})
            self.ended = first
        self.trades = sorted(trades, key=lambda t: t.trade_date)

    def problem(self, isin: str) -> tuple[str, date | None, int]:
        """Return the first day the fund's value is needed and not known, and the days left out.

        They are the days it is held on in a hole of its prices, up to the problem.
        """
        moves = [t for t in self.trades if t.isin is not None and t.isin.code == isin]
        priced = self.days.get(isin, [])
        units, at, left_out = Decimal(0), 0, 0
        for day in self.dates:
            while at < len(moves) and moves[at].trade_date <= day:
                units = _after(units, moves[at])
                at += 1
            if not units:
                continue
            place = bisect_right(priced, day)
            if not priced:
                return "none", day, left_out
            if self.ended is not None:
                return "ended", self.ended, left_out
            if place == 0:
                return "late", day, left_out
            if (day - priced[place - 1]).days <= MAX_PRICE_AGE_DAYS:
                continue
            if place == len(priced):
                return "old", day, left_out
            if (priced[place] - priced[place - 1]).days > MAX_PRICE_GAP_DAYS:
                return "gap", day, left_out
            if day in self.flows:
                return "flow", day, left_out
            left_out += 1
        return "", None, left_out


def _after(units: Decimal, move: Transaction) -> Decimal:
    """Return the units held after a transaction."""
    quantity = move.quantity or Decimal(0)
    if move.kind in _IN:
        return units + quantity
    if move.kind in _OUT:
        return units - quantity
    return units * quantity if move.kind is TransactionKind.SPLIT else units
