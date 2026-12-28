"""Read a real portfolio and value it: what ``portfolio_report`` and ``explain_portfolio`` share.

The transactions (a broker export or a native file), the price files, the funds' master data and
the ECB rates become the ledger's history, its value on every date with prices from the first
transaction on and on the days of the external flows, and the time-weighted return of every period
(design notes 2.1, 7.4a, 22.19b, 22.20). Days in a short hole of a fund's prices can be left out,
and a month without prices in its last days closed at the latest ones (design note 22.21).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from qrlab.core.errors import CurrencyError, ValidationError
from qrlab.core.money import Currency, Money
from qrlab.data.ecb import FX_DATASET, parse_ecb_fx
from qrlab.data.ecb import SOURCE as ECB_SOURCE
from qrlab.data.ecb import TERMS as ECB_TERMS
from qrlab.data.price_layouts import join_prices
from qrlab.data.provenance import Dataset, Provenance
from qrlab.data.user_csv import PriceData, load_csv_mapping, parse_price_csv
from qrlab.experiments.kinds._params import local_provenance
from qrlab.experiments.kinds._portfolio_benchmark import MONTH_END_DAYS, months_without_an_end
from qrlab.experiments.kinds._studies import raw_provenance
from qrlab.experiments.registry import RunContext
from qrlab.instruments.identifiers import Isin
from qrlab.instruments.io import load_instruments
from qrlab.instruments.master import Instrument
from qrlab.portfolio.broker_import import BrokerImport, load_broker_mapping, parse_broker_csv
from qrlab.portfolio.ledger import LedgerHistory, ToBase, replay
from qrlab.portfolio.native import parse_native_csv
from qrlab.portfolio.performance import (
    FlowTiming,
    TwrResult,
    external_flows_by_date,
    time_weighted_returns,
)
from qrlab.portfolio.valuation import (
    EcbConverter,
    PriceSeries,
    Valuation,
    days_without_prices,
    has_recent_prices,
    value_portfolio,
)

__all__ = [
    "ValueSettings",
    "ValuedPortfolio",
    "check_same_keys",
    "check_value_inputs",
    "group_keys",
    "read_portfolio",
    "read_total_returns",
    "valuation_dates",
]

_SHOWN = 6  # the most days a sentence lists


@dataclass(frozen=True)
class ValueSettings:
    """How a portfolio's files are read and valued."""

    native: bool  # the transactions: a native file, or a broker export with its mapping
    base: Currency
    timing: FlowTiming
    max_price_age_days: int
    fx_max_age_days: int | None  # None: every amount is in the base currency
    max_price_gap_days: int | None = None  # None: a day in a hole of the prices is refused


@dataclass(frozen=True)
class ValuedPortfolio:
    """A portfolio's history, its values and the files they come from."""

    imported: BrokerImport
    history: LedgerHistory
    prices: Mapping[Isin, PriceSeries]
    instruments: Mapping[Isin, Instrument]
    dates: list[date]
    valuation: Valuation
    twr: TwrResult
    to_base: ToBase
    fx: Dataset | None
    fx_description: str
    price_provenance: list[Provenance]
    fx_provenance: list[Provenance]
    price_notes: tuple[str, ...] = ()


def group_keys(names: frozenset[str], group: str) -> set[str]:
    """Return the keys given in an input group."""
    return {n.split(".", 1)[1] for n in names if n.startswith(f"{group}.")}


def check_same_keys(label: str, *keys: set[str] | None) -> None:
    """Refuse groups that go together and do not have the same keys (``None``: not one)."""
    files, mappings, *others = keys
    specs = others[0] if others else None
    if files != mappings or (specs is not None and specs != files):
        given = [sorted(files or ()), sorted(mappings or ())] + ([sorted(specs)] if specs else [])
        raise ValidationError(f"{label} need the same keys: got {given}")


def check_value_inputs(native: bool, fx_max_age_days: int | None, names: frozenset[str]) -> None:
    """Check that the transactions' mapping, the rates and the extra price files fit together."""
    if native == ("transactions_mapping" in names):
        raise ValidationError(
            'transactions_format = "native" takes no transactions_mapping input'
            if native
            else 'transactions_format = "mapped" needs a transactions_mapping input'
        )
    if ("fx" in names) != (fx_max_age_days is not None):
        raise ValidationError(
            "fx_max_age_days is required with an fx input and refused without one"
        )
    check_same_keys(
        "extra_prices and extra_prices_mapping",
        group_keys(names, "extra_prices"),
        group_keys(names, "extra_prices_mapping"),
    )


def _converter(
    context: RunContext, settings: ValueSettings
) -> tuple[ToBase, str, list[Provenance], Dataset | None]:
    """Return the converter, its report description, its provenance and the FX dataset."""
    if "fx" not in context.inputs or settings.fx_max_age_days is None:

        def base_only(amount: Money, on: date) -> Money:
            if amount.currency != settings.base:
                raise CurrencyError(
                    f"{amount.currency.code} amount in a {settings.base.code} portfolio: this "
                    "experiment kind is single-currency without an fx input (ECB reference "
                    "rates); give one to convert"
                )
            return amount

        return base_only, f"{settings.base.code} only (no conversion)", [], None
    path = context.inputs["fx"]
    provenance = raw_provenance(path, source=ECB_SOURCE, dataset=FX_DATASET, terms=ECB_TERMS)
    age = settings.fx_max_age_days
    rates = parse_ecb_fx(path.read_bytes(), provenance)
    converter = EcbConverter(rates, base=settings.base, max_age_days=age)
    return converter, f"ECB reference rates, max age {age} days", [provenance], rates


@dataclass(frozen=True)
class _Prices:
    """One file's prices of a security, and the source its mapping names."""

    source: str | None
    series: PriceSeries


def _one_series(isin: Isin, parts: Sequence[_Prices]) -> PriceSeries:
    """Return a security's prices, joining the files of one source (design note 22.20, C)."""
    first = parts[0]
    if len(parts) == 1:
        return first.series
    alike = {(p.source, p.series.currency, p.series.price_type) for p in parts}
    if len(alike) > 1 or first.source is None:
        raise ValidationError(
            f"{isin.code} is in {len(parts)} price files: they are joined only when their mappings "
            "name the same source, the same currency and the same kind of price"
        )
    try:
        joined = join_prices([p.series.prices for p in parts])
    except ValidationError as exc:
        raise ValidationError(f"{isin.code}: {exc}") from exc
    return PriceSeries(joined, first.series.currency, first.series.price_type)


def valuation_dates(
    price_days: Iterable[date], flow_days: Iterable[date], *, first: date
) -> list[date]:
    """Return the days a portfolio is valued on, in order.

    They are the days with a price from the ``first`` transaction on, and the days money came in
    or went out: the time-weighted return needs the value there, at the latest price known
    (design note 22.20, D).
    """
    priced = {d for d in price_days if d >= first}
    if not priced:
        raise ValidationError("no price dates on or after the first transaction")
    return sorted(priced | set(flow_days))


def _without_holes(
    history: LedgerHistory,
    prices: Mapping[Isin, PriceSeries],
    dates: list[date],
    flow_days: Iterable[date],
    settings: ValueSettings,
) -> tuple[list[date], list[str]]:
    """Leave out the days in a short hole of a fund's prices (design note 22.21, A).

    A day with an external flow stays: its value is needed, and the valuation refuses it.
    """
    age = settings.max_price_age_days
    if settings.max_price_gap_days is None:
        return dates, []
    found = days_without_prices(
        history, prices, dates, max_price_age_days=age,
        max_price_gap_days=settings.max_price_gap_days,
    )  # fmt: skip
    needed = set(flow_days)
    of: dict[str, list[date]] = {}
    for day, isins in found.items():
        for isin in isins if day not in needed else ():
            of.setdefault(isin.code, []).append(day)
    left = {day for days in of.values() for day in days}
    return [day for day in dates if day not in left], [
        f"{code}: its latest price was more than {age} days old on {_listed(days)}. The portfolio "
        "is not valued then, and a fall and a recovery on those days are not seen."
        for code, days in sorted(of.items())
    ]


def _with_month_ends(
    history: LedgerHistory,
    prices: Mapping[Isin, PriceSeries],
    dates: list[date],
    max_price_age_days: int,
) -> tuple[list[date], list[str]]:
    """Add the last day of the months without a date near their end (design note 22.21, B).

    Only where every security held has a price recent enough on that day.
    """
    ends = [month.end_time.date() for month in months_without_an_end(dates)]
    added = [
        day for day in ends
        if has_recent_prices(history, prices, day, max_price_age_days=max_price_age_days)
    ]  # fmt: skip
    if not added:
        return dates, []
    return sorted({*dates, *added}), [
        f"No price in the last {MONTH_END_DAYS} days of the month: the portfolio is valued at the "
        f"latest prices on {_listed(added)}."
    ]


def _listed(days: Sequence[date]) -> str:
    if len(days) > _SHOWN:
        return f"{days[0]} … {days[-1]} ({len(days)} days)"
    return ", ".join(day.isoformat() for day in days)


def read_portfolio(
    context: RunContext, settings: ValueSettings, *, by_month: bool = False
) -> ValuedPortfolio:
    """Read the files, replay the transactions and value them.

    ``by_month`` says that the portfolio is looked at from month end to month end: then a month
    without prices in its last days is closed at the latest ones.
    """
    files = context.inputs
    to_base, fx_description, fx_provenance, rates = _converter(context, settings)
    export = files["transactions"]
    export_provenance = local_provenance(export, dataset="transactions")
    imported = (
        parse_native_csv(export.read_bytes(), export_provenance)
        if settings.native
        else parse_broker_csv(
            export.read_bytes(),
            export_provenance,
            load_broker_mapping(files["transactions_mapping"]),
        )
    )
    history = replay(imported.transactions, base=settings.base, to_base=to_base)
    price_files = [("prices", files["prices"], files["prices_mapping"])]
    mappings = context.group("extra_prices_mapping")
    price_files += [
        (f"prices_{key}", path, mappings[key])
        for key, path in sorted(context.group("extra_prices").items())
    ]
    found: dict[Isin, list[_Prices]] = {}
    price_provenance: list[Provenance] = []
    price_dates: set[date] = set()
    for dataset, price_file, mapping in price_files:
        price_mapping = load_csv_mapping(mapping)
        provenance = local_provenance(price_file, dataset=dataset, source=price_mapping.source)
        data = parse_price_csv(price_file.read_bytes(), provenance, price_mapping)
        for column in data.dataset.data.columns:
            source = None if price_mapping.source is None else price_mapping.source.key
            given = _Prices(source, PriceSeries.from_price_data(data, column))
            found.setdefault(Isin(column), []).append(given)
        price_provenance.append(provenance)
        price_dates |= {d.date() for d in data.dataset.data.index}
    prices = {isin: _one_series(isin, parts) for isin, parts in found.items()}
    flows = external_flows_by_date(history)
    dates = valuation_dates(
        price_dates, flows, first=min(t.trade_date for t in imported.transactions)
    )
    dates, notes = _without_holes(history, prices, dates, flows, settings)
    if by_month:
        dates, closed = _with_month_ends(history, prices, dates, settings.max_price_age_days)
        notes += closed
    valuation = value_portfolio(
        history, prices, to_base, dates=dates, max_price_age_days=settings.max_price_age_days
    )
    instruments = {i.isin: i for i in load_instruments(files["instruments"])}
    twr = time_weighted_returns(valuation, flows, flow_timing=settings.timing)
    return ValuedPortfolio(
        imported=imported,
        history=history,
        prices=prices,
        instruments=instruments,
        dates=dates,
        valuation=valuation,
        twr=twr,
        to_base=to_base,
        fx=rates,
        fx_description=fx_description,
        price_provenance=price_provenance,
        fx_provenance=fx_provenance,
        price_notes=(
            *(
                f"{isin.code}: its prices come from {len(parts)} files of the same source, joined "
                "where they agree."
                for isin, parts in sorted(found.items(), key=lambda item: item[0].code)
                if len(parts) > 1
            ),
            *notes,
        ),
    )


def read_total_returns(context: RunContext) -> tuple[PriceData | None, list[Provenance]]:
    """Read the optional total-return series and its mapping (design note 11.1)."""
    if "total_returns" not in context.inputs:
        return None, []
    path = context.inputs["total_returns"]
    mapping = load_csv_mapping(context.inputs["total_returns_mapping"])
    provenance = local_provenance(path, dataset="total_returns", source=mapping.source)
    return parse_price_csv(path.read_bytes(), provenance, mapping), [provenance]
