"""The blocks of design note 22.16: styles, sectors, credit, UK linkers, inflation and cash.

- **Styles by region and in the US** and **US sectors**: portfolios of the Ken French Data Library,
  as published, without costs. They are known because they did well: that is selection, and every
  result that uses one says so.
- **US corporate bonds**: the zero-coupon model of the government blocks on the Treasury's HQM
  curve of companies rated AAA, AA and A. Defaults and downgrades are left out.
- **UK inflation-linked gilts**: the same model on the Bank of England's real curve, the principal
  indexed to the retail prices (RPI) of three months before.
- **Inflation of single countries**: Eurostat's HICP.
- **Cash**: the overnight rates of Switzerland (SARON), Japan (call rate) and Canada (CORRA), and
  the central banks' own policy rates where no market rate is read, which is an approximation.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pandas as pd

from qrlab.blocks.building_block import ZERO_DURATION, Build, BuildingBlock, published
from qrlab.blocks.series import (
    MAX_FIXING_GAP_DAYS,
    inflation_returns,
    monthly_curve_bond_returns,
    published_cash_returns,
    reference_cpi,
)
from qrlab.core.errors import ValidationError
from qrlab.data.bank_of_canada import CORRA_DATASET
from qrlab.data.bank_of_england import UK_REAL_CURVE_DATASET
from qrlab.data.bis import POLICY_RATES_DATASET
from qrlab.data.boj import CALL_RATE_DATASET
from qrlab.data.eurostat import COUNTRY_HICP_DATASET
from qrlab.data.ons import UK_RPI_DATASET
from qrlab.data.provenance import Dataset
from qrlab.data.snb import SARON_DATASET
from qrlab.data.us_treasury import HQM_DATASETS, combine_hqm

__all__ = [
    "CORPORATE_MATURITIES",
    "UK_LINKER_MATURITIES",
    "linker_returns",
    "more_blocks",
]

CORPORATE_MATURITIES = (5, 10, 20)
"""Maturities (years) of the US corporate bond blocks."""
UK_LINKER_MATURITIES = (5, 10, 20)
"""Maturities (years) of the UK inflation-linked blocks; the 3-year rate has gaps until 2019."""
_LINKER_RATES_FROM = {5: "1997-01", 10: "1987-04", 20: "1996-02"}
"""First month of the real rates used (checked 2026-12-22): after each maturity's last gap, and
not before April 1987, the first month end whose reference index (the RPI of January and February)
exists."""
_LINKER_FIRST = {5: "1997-02", 10: "1987-05", 20: "1996-03"}

_REGIONS = (  # id, names, the start of the files' names, first month of value, quality, momentum
    ("developed", "Developed markets", "Mercati sviluppati", "Developed",
     ("1990-07", "1990-07", "1990-11")),
    ("europe", "Europe", "Europa", "Europe", ("1990-07", "1990-07", "1990-11")),
    ("emerging", "Emerging markets", "Mercati emergenti", "Emerging_Markets",
     ("1989-07", "1991-07", "1990-01")),
)  # fmt: skip
_AS_PUBLISHED = "Ken French Data Library: value-weighted, total return, USD, as published"
_NO_COSTS = "no costs, and known because it did well in the past"
_VALUE = "large companies with the highest 30 % of book-to-market"
_QUALITY = "large companies with the highest 30 % of operating profitability"
_MOMENTUM = (
    "large companies with the highest 30 % of past returns (months -12 to -2), chosen again every "
    "month, which costs a real fund a lot"
)
_SMALL = (
    "the three small portfolios of the file together, each weighted by its number of firms times "
    "their average size in the same month"
)
_SECTORS = (  # id, names, column of 49_Industry_Portfolios, first month, more words
    ("banks", "banks", "banche", "Banks", "1926-07", ""),
    ("insurance", "insurance", "assicurazioni", "Insur", "1926-07", ""),
    ("drugs", "pharmaceuticals", "farmaceutici", "Drugs", "1926-07", ""),
    ("software", "software", "software", "Softw", "1965-07", ""),
    ("chips", "chips and electronic equipment", "chip ed elettronica", "Chips", "1926-07", ""),
    ("oil", "oil and gas", "petrolio e gas", "Oil", "1926-07", ""),
    ("food", "food", "alimentari", "Food", "1926-07", ""),
    ("gold_miners", "gold miners", "miniere d'oro", "Gold", "1963-07",
     "; few companies, 17 in 1963 and 11 in October 2026"),
)  # fmt: skip
_INFLATION = (  # column, names
    ("italy", "Italian inflation", "Inflazione italiana"),
    ("germany", "German inflation", "Inflazione tedesca"),
    ("france", "French inflation", "Inflazione francese"),
    ("spain", "Spanish inflation", "Inflazione spagnola"),
)
_POLICY_CASH = (  # id, names, currency, day count
    ("australia_cash", "Australian dollar cash (approximate)",
     "Liquidità in dollari australiani (approssimata)", "AUD", 365),
    ("sweden_cash", "Swedish krona cash (approximate)",
     "Liquidità in corone svedesi (approssimata)", "SEK", 360),
    ("norway_cash", "Norwegian krone cash (approximate)",
     "Liquidità in corone norvegesi (approssimata)", "NOK", 365),
)  # fmt: skip
_POLICY_FROM = "1999-12-01"
"""The first day of the policy rates used, so that the blocks start in January 2000."""
_MAX_POLICY_GAP_DAYS = 6
_MAX_SARON_GAP_DAYS = 6
_MAX_CALL_GAP_DAYS = 7
_GOLDEN_WEEK_2019 = frozenset({date(2019, 4, 26)})
"""The last day before Japan's ten-day holiday of 2019: eleven days without a call rate."""
_CORRA_MONTH = pd.Timestamp("2020-07-31")
"""The first whole month of the Bank of Canada's own CORRA."""


def more_blocks() -> list[BuildingBlock]:
    """Return the monthly blocks of design note 22.16, without the country equities."""
    return [
        *_regional_styles(),
        *_us_styles(),
        *_sectors(),
        *_corporate(),
        *_linkers(),
        *_country_inflation(),
        *_cash_blocks(),
    ]


def _equity(key: str, en: str, it: str, dataset: str, column: str, what: str, first: str) -> (
    BuildingBlock
):  # fmt: skip
    method = f"{_AS_PUBLISHED}; {what}"
    return BuildingBlock(
        key, en, it, "equity", "USD", (dataset,), "published", method, first,
        published(dataset, column),
    )  # fmt: skip


def _regional_styles() -> list[BuildingBlock]:
    out = []
    for key, en, it, prefix, (value, quality, momentum) in _REGIONS:
        rows = [
            ("large_value", "large-cap value", "aziende grandi, value", "ME_BE-ME", "BIG HiBM",
             _VALUE, value),
            ("small_equity", "small companies", "aziende piccole", "ME_BE-ME", "SMALL", _SMALL,
             value),
            ("quality", "large-cap quality", "aziende grandi, qualità", "ME_OP", "BIG HiOP",
             _QUALITY, quality),
            ("momentum", "large-cap momentum", "aziende grandi, momentum", "ME_Prior_12_2",
             "BIG HiPRIOR", _MOMENTUM, momentum),
        ]  # fmt: skip
        out += [
            _equity(f"{key}_{style}", f"{en}: {style_en}", f"{it}: {style_it}",
                    f"{prefix}_6_Portfolios_{sort}", column, f"{what}; {_NO_COSTS}", first)
            for style, style_en, style_it, sort, column, what, first in rows
        ]  # fmt: skip
    return out


def _us_styles() -> list[BuildingBlock]:
    rows = [
        ("us_low_volatility", "US low-volatility equities", "Azioni USA poco volatili",
         "Portfolios_Formed_on_VAR", "Lo 20",
         "the fifth of the stocks with the lowest variance of daily returns", "1963-07"),
        ("us_high_dividend", "US high-dividend equities", "Azioni USA ad alto dividendo",
         "Portfolios_Formed_on_D-P", "Hi 30",
         "the 30 % of the stocks that pay dividends with the highest yield", "1927-07"),
        ("us_quality", "US large-cap quality", "Azioni USA grandi, qualità",
         "6_Portfolios_ME_OP_2x3", "BIG HiOP", _QUALITY, "1963-07"),
        ("us_momentum", "US large-cap momentum", "Azioni USA grandi, momentum",
         "6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR", _MOMENTUM, "1927-01"),
    ]  # fmt: skip
    return [
        _equity(key, en, it, dataset, column, f"{what}; {_NO_COSTS}", first)
        for key, en, it, dataset, column, what, first in rows
    ]


def _sectors() -> list[BuildingBlock]:
    return [
        _equity(f"us_sector_{key}", f"US sector: {en}", f"Comparto USA: {it}",
                "49_Industry_Portfolios", column,
                f"industry {column!r} of 49, by SIC code, not GICS{more}; no costs", first)
        for key, en, it, column, first, more in _SECTORS
    ]  # fmt: skip


def _corporate_build(years: int) -> Build:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = combine_hqm([data[name].data for name in HQM_DATASETS])
        short, long = curve[f"HQM{years - 1:02d}"], curve[f"HQM{years:02d}"]
        return monthly_curve_bond_returns(short, long, maturity=years)

    return build


def _corporate() -> list[BuildingBlock]:
    return [
        BuildingBlock(
            f"us_corp_{y}y",
            f"US corporate bonds, {y} years",
            f"Obbligazioni aziendali USA, {y} anni",
            "credit",
            "USD",
            HQM_DATASETS,
            "model",
            f"Model: a {y}-year zero-coupon bond on the US Treasury's end-of-month HQM curve of "
            "companies rated AAA, AA and A, rolled each month from month end to month end; "
            "defaults and downgrades are left out, so it earns a little more than a fund; the "
            f"rates have two decimals; {ZERO_DURATION}",
            "1984-02",
            _corporate_build(y),
        )
        for y in CORPORATE_MATURITIES
    ]


def linker_returns(
    curve_short: pd.Series, curve_long: pd.Series, prices: pd.Series, *, maturity: int
) -> pd.Series:
    r"""Return the monthly model returns of a ``maturity``-year UK inflation-linked zero.

    A real zero on a month-end curve (:func:`~qrlab.blocks.series.monthly_curve_bond_returns`)
    with its principal indexed to the reference index of each month end:

    .. math:: (1 + r^{\text{real}}) \cdot \frac{\text{Ref RPI}_{\text{end}}}
              {\text{Ref RPI}_{\text{start}}} - 1.

    The reference index is that of the gilts issued since September 2005, the RPI of three and two
    months before, interpolated by day as :func:`~qrlab.blocks.series.reference_cpi` does; older
    gilts lag by eight months.
    """
    real = monthly_curve_bond_returns(curve_short, curve_long, maturity=maturity)
    ends = pd.DatetimeIndex(real.index)
    starts = pd.DatetimeIndex([ends[0] - pd.offsets.MonthEnd(1), *ends[:-1]])
    growth = reference_cpi(prices, ends).to_numpy() / reference_cpi(prices, starts).to_numpy()
    out = (1.0 + real.to_numpy()) * growth - 1.0
    return pd.Series(out, index=real.index, name=f"linker_{maturity}y")


def _linker(years: int) -> Build:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = data[UK_REAL_CURVE_DATASET].data.loc[_LINKER_RATES_FROM[years] :]
        short, long = curve[f"RLC{years - 1:02d}"], curve[f"RLC{years:02d}"]
        return linker_returns(short, long, data[UK_RPI_DATASET].data["RPI"], maturity=years)

    return build


def _linkers() -> list[BuildingBlock]:
    return [
        BuildingBlock(
            f"uk_linker_{y}y",
            f"UK inflation-linked bonds, {y} years",
            f"Titoli di Stato britannici indicizzati all'inflazione, {y} anni",
            "inflation_linked",
            "GBP",
            (UK_REAL_CURVE_DATASET, UK_RPI_DATASET),
            "model",
            f"Model: a {y}-year real zero-coupon bond on the Bank of England's implied real curve, "
            "its principal indexed to the retail prices (RPI) of three months before, by day, "
            f"rolled each month from month end to month end; {ZERO_DURATION}",
            _LINKER_FIRST[y],
            _linker(y),
        )
        for y in UK_LINKER_MATURITIES
    ]


def _hicp(country: str) -> Build:
    return lambda data: inflation_returns(data[COUNTRY_HICP_DATASET].data[country])


def _country_inflation() -> list[BuildingBlock]:
    return [
        BuildingBlock(
            f"{country}_inflation",
            en,
            it,
            "inflation",
            "EUR",
            (COUNTRY_HICP_DATASET,),
            "published",
            "Month-on-month change of the country's HICP, all items, not seasonally adjusted "
            "(Eurostat)",
            "1996-02",
            _hicp(country),
        )
        for country, en, it in _INFLATION
    ]


def _policy(currency: str, day_count: int) -> Build:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        rates = data[POLICY_RATES_DATASET].data[currency].loc[_POLICY_FROM:]
        return published_cash_returns(
            rates, name=f"{currency} policy rate", day_count=day_count,
            max_gap_days=_MAX_POLICY_GAP_DAYS,
        )  # fmt: skip

    return build


def _canada(data: Mapping[str, Dataset]) -> pd.Series:
    corra = published_cash_returns(
        data[CORRA_DATASET].data["CORRA"], name="CORRA", day_count=365,
        max_gap_days=MAX_FIXING_GAP_DAYS,
    )  # fmt: skip
    if corra.index[0] != _CORRA_MONTH:
        raise ValidationError(f"CORRA's first whole month is {corra.index[0]:%Y-%m}, not 2020-07")
    before = _policy("CAD", 365)(data)
    before = before.loc[: _CORRA_MONTH - pd.offsets.MonthEnd(1)]
    if before.index[-1] != _CORRA_MONTH - pd.offsets.MonthEnd(1):
        raise ValidationError("the Bank of Canada's policy rate must reach June 2020")
    return pd.concat([before, corra])


def _cash_blocks() -> list[BuildingBlock]:
    def one(
        key: str, en: str, it: str, currency: str, datasets: tuple[str, ...], method: str,
        first: str, build: Build,
    ) -> BuildingBlock:  # fmt: skip
        return BuildingBlock(
            key, en, it, "cash", currency, datasets, "published", method, first, build
        )

    published_days = "the business days are the days the rate was published"
    approximate = (
        "Approximate: the central bank's policy rate, not a market rate, compounded {day_count}; "
        "in the pound, the euro and the dollar a policy rate was above cash by 0.05 % to 0.41 % "
        "a year; not used to hedge a currency"
    )
    return [
        one(
            "swiss_cash", "Swiss franc cash", "Liquidità in franchi svizzeri", "CHF",
            (SARON_DATASET,), f"SARON, compounded ACT/360; {published_days}", "1999-07",
            lambda data: published_cash_returns(
                data[SARON_DATASET].data["SARON"], name="SARON", day_count=360,
                max_gap_days=_MAX_SARON_GAP_DAYS,
            ),
        ),
        one(
            "japan_cash", "Japanese yen cash", "Liquidità in yen", "JPY", (CALL_RATE_DATASET,),
            "The uncollateralized overnight call rate (Bank of Japan), compounded ACT/365; "
            f"{published_days}", "1998-02",
            lambda data: published_cash_returns(
                data[CALL_RATE_DATASET].data["CALL"], name="call rate", day_count=365,
                max_gap_days=_MAX_CALL_GAP_DAYS, known_gaps=_GOLDEN_WEEK_2019,
            ),
        ),
        one(
            "canada_cash", "Canadian dollar cash", "Liquidità in dollari canadesi", "CAD",
            (POLICY_RATES_DATASET, CORRA_DATASET),
            "CORRA from July 2020 (Bank of Canada), compounded ACT/365; before it, approximate: "
            "the Bank's target rate; not used to hedge a currency", "2000-01", _canada,
        ),
        *(
            one(key, en, it, currency, (POLICY_RATES_DATASET,),
                approximate.format(day_count=f"ACT/{day_count}"), "2000-01",
                _policy(currency, day_count))
            for key, en, it, currency, day_count in _POLICY_CASH
        ),
    ]  # fmt: skip
