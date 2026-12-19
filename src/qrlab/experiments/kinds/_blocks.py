"""What the building-block kinds share: inputs, own series, terms and notices (14.1, 14.2).

``asset_history`` and ``history_lab`` read the same source files, accept the same own series
and follow the same rules for currency and real terms; this module holds them once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from qrlab.blocks import (
    BOND_MATURITIES,
    CATALOGUE,
    MAX_TER,
    NATIVE,
    OWN_ASSET_CLASSES,
    PRICE_INDICES,
    BlockHistory,
    BuildingBlock,
    Splice,
    block,
    block_returns,
    check_own_key,
    check_shares,
    mix_returns,
    needed_datasets,
    own_block,
    price_returns,
    real_currency,
    splice,
    unfinished_month,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bank_of_england import (
    BANK_OF_ENGLAND_DATASETS,
    SONIA_DATASET,
    SONIA_TERMS,
    UK_CURVE_DATASET,
    parse_sonia,
    parse_uk_curve,
)
from qrlab.data.bank_of_england import SOURCE as BANK_OF_ENGLAND_SOURCE
from qrlab.data.bls import CPI_DATASETS, DISCLAIMER, parse_cpi
from qrlab.data.bls import SOURCE as BLS_SOURCE
from qrlab.data.bls import TERMS as BLS_TERMS
from qrlab.data.bundesbank import SOURCE as BUNDESBANK_SOURCE
from qrlab.data.bundesbank import TERMS as BUNDESBANK_TERMS
from qrlab.data.bundesbank import parse_bundesbank_curve
from qrlab.data.ecb import (
    FX_DATASET,
    parse_ecb_fx,
    parse_eonia,
    parse_estr,
    parse_eurosystem_gold,
    parse_hicp,
    parse_yield_curve,
)
from qrlab.data.ecb import SOURCE as ECB_SOURCE
from qrlab.data.ecb import TERMS as ECB_TERMS
from qrlab.data.federal_reserve import SOURCE as FEDERAL_RESERVE_SOURCE
from qrlab.data.federal_reserve import TERMS as FEDERAL_RESERVE_TERMS
from qrlab.data.federal_reserve import (
    US_CURVE_DATASET,
    US_REAL_CURVE_DATASET,
    parse_us_curve,
    parse_us_real_curve,
)
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.jst import SOURCE as JST_SOURCE
from qrlab.data.jst import TERMS as JST_TERMS
from qrlab.data.jst import parse_jst
from qrlab.data.ken_french import (
    KEN_FRENCH_DATASETS,
    SIZE_VALUE_WEIGHTED_MONTHLY,
    VALUE_WEIGHTED_MONTHLY,
    parse_ken_french,
)
from qrlab.data.ken_french import SOURCE as KEN_FRENCH_SOURCE
from qrlab.data.ken_french_countries import COUNTRIES_DATASET, parse_ken_french_countries
from qrlab.data.mof_japan import JGB_CURRENT_DATASET, JGB_HISTORY_DATASET, parse_jgb_curve
from qrlab.data.mof_japan import SOURCE as MOF_SOURCE
from qrlab.data.mof_japan import TERMS as MOF_TERMS
from qrlab.data.nbb import OLO_CURVE_DATASET, parse_olo_curve
from qrlab.data.nbb import SOURCE as NBB_SOURCE
from qrlab.data.nbb import TERMS as NBB_TERMS
from qrlab.data.ons import SOURCE as ONS_SOURCE
from qrlab.data.ons import TERMS as ONS_TERMS
from qrlab.data.ons import UK_CPI_DATASET, parse_uk_cpi
from qrlab.data.provenance import Dataset, Provenance
from qrlab.data.snb import (
    GOLD_DATASET,
    SWISS_CURVE_DATASET,
    parse_gold_reserves,
    parse_swiss_curve,
)
from qrlab.data.snb import SOURCE as SNB_SOURCE
from qrlab.data.snb import TERMS as SNB_TERMS
from qrlab.data.user_csv import PriceType, load_csv_mapping, parse_price_csv
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import choice, local_provenance, number, text
from qrlab.experiments.kinds._studies import ken_french_provenance, raw_provenance
from qrlab.experiments.registry import RunContext
from qrlab.experiments.schema import Field, FieldKind, Help, InputSpec
from qrlab.lab import check_weights

__all__ = [
    "GROUPS",
    "INPUTS",
    "INPUT_OF",
    "MAX_CANDIDATES",
    "OWN_NOTICE",
    "Own",
    "OwnPrices",
    "RunData",
    "against_datasets",
    "block_notices",
    "check_inputs",
    "check_native",
    "check_terms",
    "input_specs",
    "interpolated_years",
    "load",
    "missing_inputs",
    "own_blocks",
    "own_prices",
    "parse_candidates",
    "parse_own",
    "refuse_native_own",
    "run_data",
    "source_of",
    "splice_datasets",
    "splice_own",
]

_CURVE = sorted({m for years in BOND_MATURITIES for m in (years - 1, years)})
INPUTS: Mapping[str, str] = {
    "kf_us": "F-F_Research_Data_Factors",
    "kf_developed": "Developed_3_Factors",
    "kf_europe": "Europe_3_Factors",
    "kf_emerging": "Emerging_5_Factors",
    "kf_japan": "Japan_3_Factors",
    "kf_asia_pacific": "Asia_Pacific_ex_Japan_3_Factors",
    "kf_north_america": "North_America_3_Factors",
    "kf_world_ex_us": "Developed_ex_US_3_Factors",
    "kf_countries": COUNTRIES_DATASET,
    "kf_industries": "10_Industry_Portfolios",
    "kf_size_value": "6_Portfolios_2x3",
    "kf_size": "Portfolios_Formed_on_ME",
    "ecb_fx": FX_DATASET,
    "eonia": "eonia",
    "estr": "estr",
    "hicp": "hicp_euro_area",
    **{f"yc_{years}y": f"yc_aaa_spot_{years}y" for years in _CURVE},
    **{f"bund_{years}y": f"bund_spot_{years}y" for years in _CURVE},
    "us_curve": US_CURVE_DATASET,
    "us_real_curve": US_REAL_CURVE_DATASET,
    **{f"us_cpi_{name.split('_')[1]}": name for name in CPI_DATASETS},
    "uk_cpi": UK_CPI_DATASET,
    "uk_curve": UK_CURVE_DATASET,
    "swiss_curve": SWISS_CURVE_DATASET,
    "belgian_curve": OLO_CURVE_DATASET,
    "jgb_history": JGB_HISTORY_DATASET,
    "jgb_current": JGB_CURRENT_DATASET,
    "snb_reserves": GOLD_DATASET,
    "eurosystem_gold_value": "eurosystem_gold_value",
    "eurosystem_gold_ounces": "eurosystem_gold_ounces",
    "sonia": SONIA_DATASET,
    "jst": JST_DATASET,
}
"""Input name -> source dataset."""
_SECTIONS = {
    "10_Industry_Portfolios": VALUE_WEIGHTED_MONTHLY,
    "6_Portfolios_2x3": VALUE_WEIGHTED_MONTHLY,
    "Portfolios_Formed_on_ME": SIZE_VALUE_WEIGHTED_MONTHLY,
}
"""The section the blocks read of the Ken French files that hold several."""
_CENTRAL_BANKS = {
    US_CURVE_DATASET: (FEDERAL_RESERVE_SOURCE, FEDERAL_RESERVE_TERMS),
    US_REAL_CURVE_DATASET: (FEDERAL_RESERVE_SOURCE, FEDERAL_RESERVE_TERMS),
    SWISS_CURVE_DATASET: (SNB_SOURCE, SNB_TERMS),
    GOLD_DATASET: (SNB_SOURCE, SNB_TERMS),
    OLO_CURVE_DATASET: (NBB_SOURCE, NBB_TERMS),
    JGB_HISTORY_DATASET: (MOF_SOURCE, MOF_TERMS),
    JGB_CURRENT_DATASET: (MOF_SOURCE, MOF_TERMS),
    UK_CPI_DATASET: (ONS_SOURCE, ONS_TERMS),
    **dict.fromkeys(CPI_DATASETS, (BLS_SOURCE, BLS_TERMS)),
    **{
        dataset: (BANK_OF_ENGLAND_SOURCE, terms)
        for dataset, (_, terms) in BANK_OF_ENGLAND_DATASETS.items()
    },
}
"""Source and terms of each dataset of design note 22.2 (the price indices of 22.2b too) and of
the Swiss National Bank's gold reserves (22.3) and of the Belgian and Japanese curves (22.4)."""
INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}
GROUPS = ("own_series", "own_series_mapping")
MAX_CANDIDATES = 6
"""The most candidate allocations a lab compares."""
_OWN_KEYS = {"column", "name_en", "name_it", "asset_class", "returns"}
_COMPARED_KEYS = {"against", "ter", "hedged_to"}  # asset_history only (15.4a)
_SPLICED_KEYS = {"against", "before"}  # a series continued by its blocks (15.4b)
_HICP_LAG_DAYS = 17  # the HICP's availability is recorded but not used: a history is not a backtest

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
_FOREIGN_BOND_NOTICE = (
    "US, UK and Swiss government bond blocks are a model: a constant-maturity zero-coupon bond on "
    "the central bank's curve, rolled monthly, in the bonds' own currency; a zero is more "
    "sensitive to rates than a coupon-bond index of the same maturity."
)
_PAR_BOND_NOTICE = (
    "Belgian and Japanese government bond blocks are a model: the published yields of the "
    "National Bank of Belgium and of Japan's Ministry of Finance are taken as par yields (the "
    "sources do not say), bootstrapped to zero-coupon rates and a constant-maturity zero rolled "
    "monthly, in the bonds' own currency. On the Bundesbank's curve this method's error was "
    "below 0.01 % a year on average (design note 22.4); a zero is more sensitive to rates than a "
    "coupon-bond index of the same maturity."
)
_TIPS_NOTICE = (
    "US inflation-linked blocks are a model: a constant-maturity real zero-coupon bond on the "
    "Federal Reserve Board's TIPS curve, its principal indexed to the Treasury's reference CPI "
    "(the CPI-U of three months before, by day), rolled monthly; without the floor that protects "
    "the principal at maturity. The real curve carries the liquidity of TIPS, large in late 2008."
)
_OCTOBER_2025_NOTICE = (
    "The US CPI-U of October 2025 was not published (the 2025 lapse in appropriations): it is "
    "325.604, the value the US Treasury used to index its bonds. US inflation of October and "
    "November 2025 together does not depend on it."
)
_GOLD_NOTICE = (
    "Gold is a price implied by central banks' reserves, their value over their fine ounces, not "
    "a fund: the Eurosystem's (ECB) to December 2010, in dollars at the ECB's rate, and the Swiss "
    "National Bank's from January 2011, each return within one source; no income, no storage or "
    "fund costs. The banks value gold at the LBMA Gold Price, a licensed benchmark: the price "
    "series is for private research and is not published."
)
_CENTRAL_BANK_NOTICES = {
    US_CURVE_DATASET: "Source: Board of Governors of the Federal Reserve System (US curve), a "
    "staff research product that can be revised without notice; a month counts once the file "
    "holds a day of the next.",
    UK_CURVE_DATASET: "Source: Bank of England (UK curve); for personal or internal "
    "non-commercial use.",
    SWISS_CURVE_DATASET: "Source: Swiss National Bank (Swiss curve), converted from annually to "
    "continuously compounded rates; for non-commercial use.",
    SONIA_DATASET: f"{SONIA_TERMS}.",
    US_REAL_CURVE_DATASET: "Source: Board of Governors of the Federal Reserve System (TIPS "
    "curve), a staff research product that can be revised without notice; a month counts once "
    "the file holds a day of the next.",
    UK_CPI_DATASET: f"UK CPI: {ONS_TERMS}.",
    GOLD_DATASET: "Source: Swiss National Bank (gold reserves); for non-commercial use.",
    OLO_CURVE_DATASET: "Source: National Bank of Belgium (NBB.Stat), OLO reference rates; the "
    "blocks are our own calculation from them; for non-commercial use.",
    JGB_HISTORY_DATASET: "Source: Ministry of Finance Japan, Interest Rate "
    "(https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/index.htm), Public Data "
    "License 1.0 (https://www.digital.go.jp/en/resources/open_data/public_data_license_v1.0); "
    "the blocks were created by editing it.",
}
"""What each curve or rate of design note 22.2 requires to be said."""
OWN_NOTICE = (
    "Own series are the owner's files, downloaded by hand: qrlab neither checks nor "
    "redistributes them."
)
_OWN_LAB_NOTICE = (
    "An own series is the fund as it was, with its costs and its tracking of its index; a "
    "block is not: they are compared as they are. Months continued by blocks carry no fund "
    "costs."
)
_AGAINST_NOTICE = (
    "Block difference and block tracking error compare an own series with the blocks it is "
    "mapped to, rebalanced monthly to the stated shares, on nominal returns in the run's "
    "currency over the months both have: they include the fund's tracking of its index and the "
    "index's difference from the blocks (another provider and universe, net or gross dividends, "
    "drifting shares), so they are not a tracking difference."
)
_SPLICE_NOTE = (
    "{key} is the owner's fund from {own_from:%Y-%m} and its blocks ({blocks}) before, to "
    "{blocks_to:%Y-%m}: the blocks' months carry no fund costs and no measured difference."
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
class Own:
    """One own series as the config states it."""

    key: str
    column: str
    name_en: str
    name_it: str
    asset_class: str
    total: bool
    against: Mapping[str, float] | None = None
    ter: float | None = None
    hedged_to: str | None = None
    before: bool = False

    @property
    def against_text(self) -> str:
        """The blocks and shares as one line, ``developed_equity 0.9 + emerging_equity 0.1``."""
        return " + ".join(f"{k} {v:g}" for k, v in (self.against or {}).items())


def parse_own(
    parameters: Mapping[str, object],
    *,
    compared: bool = False,
    spliced: bool = False,
    exposure: bool = False,
) -> tuple[Own, ...]:
    """Read ``[parameters.own_series.<key>]`` (absent: none).

    With ``compared`` (``asset_history``), an own series may also give ``against`` (its blocks
    and shares), ``ter`` and ``hedged_to`` (15.4a). With ``spliced``, it may give ``before =
    "blocks"`` with ``against``, to be continued backwards by those blocks (15.4b); without
    ``compared``, ``against`` is read only for that, so it needs ``before``. With ``exposure``
    (the shock lab, design note 22.5), ``against`` says what the fund holds: it needs no
    ``before`` and allows price returns, and ``hedged_to`` is refused.
    """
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
        optional = (_COMPARED_KEYS if compared else set()) | (_SPLICED_KEYS if spliced else set())
        if exposure:
            optional = {"against", "hedged_to"}
        require_keys(spec, required=_OWN_KEYS, optional=optional, where=where)
        total = choice(spec, "returns", {"total", "price"}) == "total"
        if exposure:
            if "hedged_to" in spec:
                raise ValidationError(
                    f"{where} hedged_to: the blocks are not hedged, so a currency shock through "
                    "them would be wrong for a hedged fund; leave against out and type its shock"
                )
            against = (
                check_shares(spec["against"], f"{where} against") if "against" in spec else None
            )
            out.append(
                Own(
                    key=key,
                    column=text(spec, "column"),
                    name_en=text(spec, "name_en"),
                    name_it=text(spec, "name_it"),
                    asset_class=choice(spec, "asset_class", set(OWN_ASSET_CLASSES)),
                    total=total,
                    against=against,
                )
            )
            continue
        against, ter, hedged_to = _comparison(spec, where, total)
        before = "before" in spec
        if before:
            choice(spec, "before", {"blocks"})
            if against is None:
                raise ValidationError(
                    f'{where} before = "blocks" continues the series by the blocks of against: '
                    "give against"
                )
        elif against is not None and not compared:
            raise ValidationError(
                f'{where} against continues the series by its blocks here: give before = "blocks"'
            )
        out.append(
            Own(
                key=key,
                column=text(spec, "column"),
                name_en=text(spec, "name_en"),
                name_it=text(spec, "name_it"),
                asset_class=choice(spec, "asset_class", set(OWN_ASSET_CLASSES)),
                total=total,
                against=against,
                ter=ter,
                hedged_to=hedged_to,
                before=before,
            )
        )
    return tuple(out)


def _comparison(
    spec: Mapping[str, object], where: str, total: bool
) -> tuple[dict[str, float] | None, float | None, str | None]:
    """Read and check ``against``, ``ter`` and ``hedged_to`` (design note 15.4)."""
    hedged_to = None
    if "hedged_to" in spec:
        hedged_to = text(spec, "hedged_to")
        if len(hedged_to) != 3 or not hedged_to.isalpha() or not hedged_to.isupper():
            raise ValidationError(f"{where} hedged_to must be a currency code like EUR")
    if "against" not in spec:
        if "ter" in spec:
            raise ValidationError(f"{where} ter is shown beside the comparison: give against")
        return None, None, hedged_to
    against = check_shares(spec["against"], f"{where} against")
    if not total:
        raise ValidationError(
            f'{where} against needs returns = "total": price returns leave the dividends out, '
            "and they would read as a difference"
        )
    if hedged_to is not None:
        raise ValidationError(
            f"{where} is hedged to {hedged_to} and the blocks are not: the hedge would read as "
            "a difference, so it is not compared with them"
        )
    ter = None
    if "ter" in spec:
        ter = number(spec, "ter")
        if not 0.0 <= ter < MAX_TER:
            raise ValidationError(
                f"{where} ter must be a fraction a year in [0, {MAX_TER}), got {ter}"
            )
    return against, ter, hedged_to


def parse_candidates(value: object, names: list[str]) -> dict[str, dict[str, float]]:
    """Read ``candidates``: up to six tables ``name = { block = weight }`` adding up to 1."""
    if not isinstance(value, dict) or not value:
        raise ValidationError("candidates must be a table: name = { block = weight }")
    if len(value) > MAX_CANDIDATES:
        raise ValidationError(f"at most {MAX_CANDIDATES} candidates, got {len(value)}")
    out = {}
    for name, weights in value.items():
        if not isinstance(weights, dict) or not weights:
            raise ValidationError(f"candidate {name}: weights must be a table block = weight")
        values = {str(k): number(weights, k) for k in weights}
        try:  # every weight's block must be chosen; the candidate's blocks are those it names
            check_weights(values, [n for n in names if n in values])
        except ValidationError as exc:
            raise ValidationError(f"candidate {name}: {exc}") from None
        out[str(name)] = values
    return out


def check_terms(
    raw: object, currency: str, real: bool, own: tuple[Own, ...]
) -> list[BuildingBlock]:
    """Check the blocks, the currency and real terms of a config; return the chosen blocks."""
    if not isinstance(raw, list) or not all(isinstance(b, str) for b in raw) or not (raw or own):
        raise ValidationError(
            "blocks must be a list of building blocks, non-empty unless own_series are given"
        )
    for name in raw:
        block(name)
    if len(set(raw)) != len(raw):
        raise ValidationError("blocks: a building block is listed twice")
    if currency != NATIVE and (len(currency) != 3 or not currency.isupper()):
        raise ValidationError(f"currency must be an ISO code or {NATIVE!r}, got {currency!r}")
    chosen = [block(b) for b in raw]
    annual = [b for b in chosen if b.frequency is Frequency.ANNUAL]
    if annual and (len(annual) != len(chosen) or own):
        raise ValidationError("annual JST blocks and monthly blocks cannot share a table")
    if annual and currency != NATIVE:
        raise ValidationError('annual JST blocks stay in their own currency: currency = "native"')
    general = [b for b in chosen if b.deflator is None]
    if real and (general or own):
        if currency == NATIVE and own:
            raise ValidationError(
                "real terms with own series need the run's currency: EUR, USD or GBP, since an "
                'own series\' currency is known only from its file; not currency = "native"'
            )
        real_currency(general, currency)
    return chosen


def refuse_native_own(currency: str, own: tuple[Own, ...]) -> None:
    """Refuse ``native`` with own series: a lab's columns must share one currency (22.5).

    An own series' currency is known only when its file is read, so a native run could mix
    it with blocks in another one.
    """
    if own and currency == NATIVE:
        raise ValidationError(
            "own series need the run's currency (an ISO code such as EUR), since a series' "
            'currency is known only from its file; not currency = "native"'
        )


def missing_inputs(
    needed: list[str], given: frozenset[str] | set[str], who: str, kind: str
) -> None:
    """Refuse a run whose ``needed`` datasets have no input among ``given``."""
    missing = sorted(INPUT_OF[d] for d in needed if INPUT_OF[d] not in given)
    if missing:
        raise ValidationError(f"[inputs] for {kind}: {who} need {missing}")


def check_inputs(needed: list[str], given: frozenset[str], own: tuple[Own, ...], kind: str) -> None:
    """Check the inputs the chosen blocks need and that the own series' keys agree.

    An own series' currency is known only from its mapping: whether it needs the FX rates is
    checked when the run reads it.
    """
    missing_inputs(needed, given, "the chosen blocks", kind)

    def keys(group: str) -> set[str]:
        return {n.split(".", 1)[1] for n in given if n.startswith(f"{group}.")}

    files, mappings = keys("own_series"), keys("own_series_mapping")
    specs = {o.key for o in own}
    if not files == mappings == specs:
        raise ValidationError(
            "own_series, own_series_mapping and [parameters.own_series] need the same keys: "
            f"got {[sorted(files), sorted(mappings), sorted(specs)]}"
        )


def _parser(dataset: str) -> Callable[[bytes, Provenance], Dataset]:
    if dataset in KEN_FRENCH_DATASETS:
        return lambda content, p: parse_ken_french(
            content, p, frequency=Frequency.MONTHLY, section=_SECTIONS.get(dataset)
        )
    parsers: dict[str, Callable[[bytes, Provenance], Dataset]] = {
        COUNTRIES_DATASET: parse_ken_french_countries,
        FX_DATASET: parse_ecb_fx,
        "eonia": parse_eonia,
        US_CURVE_DATASET: parse_us_curve,
        UK_CURVE_DATASET: parse_uk_curve,
        SWISS_CURVE_DATASET: parse_swiss_curve,
        OLO_CURVE_DATASET: parse_olo_curve,
        JGB_HISTORY_DATASET: parse_jgb_curve,
        JGB_CURRENT_DATASET: parse_jgb_curve,
        GOLD_DATASET: parse_gold_reserves,
        "eurosystem_gold_value": parse_eurosystem_gold,
        "eurosystem_gold_ounces": parse_eurosystem_gold,
        SONIA_DATASET: parse_sonia,
        US_REAL_CURVE_DATASET: parse_us_real_curve,
        UK_CPI_DATASET: parse_uk_cpi,
        **dict.fromkeys(CPI_DATASETS, parse_cpi),
        "estr": parse_estr,
        "hicp_euro_area": lambda c, p: parse_hicp(c, p, publication_lag_days=_HICP_LAG_DAYS),
    }
    return parsers.get(dataset, parse_yield_curve)


def source_of(dataset: str) -> str:
    """Return the source (raw-store folder) of one of the blocks' datasets."""
    if dataset in KEN_FRENCH_DATASETS or dataset == COUNTRIES_DATASET:
        return KEN_FRENCH_SOURCE
    if dataset == JST_DATASET:
        return JST_SOURCE
    if dataset.startswith("bund_spot_"):
        return BUNDESBANK_SOURCE
    return _CENTRAL_BANKS[dataset][0] if dataset in _CENTRAL_BANKS else ECB_SOURCE


def load(path: Path, dataset: str) -> Dataset:
    """Read and parse one source file, with its provenance."""
    source = source_of(dataset)
    if source == KEN_FRENCH_SOURCE:
        provenance = ken_french_provenance(path, dataset)
    elif source == JST_SOURCE:
        provenance = raw_provenance(path, source=JST_SOURCE, dataset=dataset, terms=JST_TERMS)
        return parse_jst(path.read_bytes(), provenance)
    elif source == BUNDESBANK_SOURCE:
        provenance = raw_provenance(
            path, source=BUNDESBANK_SOURCE, dataset=dataset, terms=BUNDESBANK_TERMS
        )
        return parse_bundesbank_curve(path.read_bytes(), provenance)
    else:
        _, terms = _CENTRAL_BANKS.get(dataset, (ECB_SOURCE, ECB_TERMS))
        provenance = raw_provenance(path, source=source, dataset=dataset, terms=terms)
    return _parser(dataset)(path.read_bytes(), provenance)


@dataclass(frozen=True)
class OwnPrices:
    """One own series' prices as its file gives them, with its currency and price type."""

    prices: pd.Series
    currency: str
    price_type: PriceType
    file_name: str


def own_prices(context: RunContext, spec: Own) -> OwnPrices:
    """Read one own series' column from its file with its mapping, and check its kind."""
    path = context.group("own_series")[spec.key]
    mapping = load_csv_mapping(context.group("own_series_mapping")[spec.key])
    provenance = local_provenance(path, dataset=f"own_series_{spec.key}", source=mapping.source)
    data = parse_price_csv(path.read_bytes(), provenance, mapping)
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
    currency = data.dataset.currency
    assert currency is not None  # a price mapping always declares its currency
    prices = data.dataset.data[spec.column].rename(spec.key)
    return OwnPrices(prices, currency.code, price_type, path.name)


def own_blocks(context: RunContext, own: tuple[Own, ...]) -> tuple[list[BuildingBlock], list[str]]:
    """Build each own series' block; return them and the notes on cut months."""
    blocks, notes = [], []
    for spec in own:
        read = own_prices(context, spec)
        price_type, prices = read.price_type, read.prices
        returns, cut = price_returns(prices)
        if cut:
            notes.append(f"{spec.key}: the file's last month is incomplete and left out.")
        kind = "total" if spec.total else "price"
        method = (
            f"The owner's file {read.file_name}: month-end {kind} returns of {spec.column} "
            f"({price_type.value} in the mapping)"
        )
        if spec.against:
            method += f"; compared with {spec.against_text}"
        if spec.hedged_to:
            method += f"; hedged to {spec.hedged_to}"
        blocks.append(
            own_block(
                spec.key,
                returns,
                name_en=spec.name_en,
                name_it=spec.name_it,
                asset_class=spec.asset_class,
                currency=read.currency,
                method=method,
            )
        )
    return blocks, notes


def check_native(spec: Own, fund: BuildingBlock, currency: str) -> None:
    """Refuse, in native currency, an own series whose blocks are in another currency."""
    if currency != NATIVE:
        return
    others = sorted({block(b).currency for b in spec.against or {}} - {fund.currency})
    if others:
        raise ValidationError(
            f"own series {spec.key} is in {fund.currency} and its blocks in {others}: "
            "compare them in one currency (set currency)"
        )


def against_datasets(own: tuple[Own, ...]) -> list[str]:
    """Return the source datasets of the blocks that continue an own series."""
    names = {
        d for spec in own if spec.before for b in spec.against or {} for d in block(b).datasets
    }
    return sorted(names)


def splice_datasets(own: tuple[Own, ...], blocks: list[BuildingBlock]) -> list[str]:
    """Return what the blocks continuing an own series need, in the series' own currency."""
    names: set[str] = set()
    for spec, fund in zip(own, blocks, strict=True):
        if spec.before:
            names |= set(
                needed_datasets(list(spec.against or {}), currency=fund.currency, real=False)
            )
    return sorted(names)


def splice_own(
    own: tuple[Own, ...],
    blocks: list[BuildingBlock],
    datasets: Mapping[str, Dataset],
    currency: str,
) -> tuple[list[BuildingBlock], dict[str, Splice], list[str]]:
    """Continue each own series with ``before`` by its blocks (design note 15.4, step 15.4b).

    The blocks' mix is built in the series' own currency, nominal, so the continued series is
    then converted and deflated like any own series. Return the blocks to use, the splices by
    key and their notices; a series without ``before`` is returned unchanged.
    """
    out, splices, notes = [], {}, []
    for spec, fund in zip(own, blocks, strict=True):
        if not spec.before:
            out.append(fund)
            continue
        assert spec.against is not None  # parse_own requires it
        check_native(spec, fund, currency)
        history = block_returns([*spec.against], datasets, currency=fund.currency, real=False)
        mix = mix_returns(history.returns, spec.against)
        result = splice(fund.returns(datasets), mix)
        splices[spec.key] = result
        out.append(
            own_block(
                spec.key,
                result.returns,
                name_en=spec.name_en,
                name_it=spec.name_it,
                asset_class=spec.asset_class,
                currency=fund.currency,
                method=f"{fund.method}; continued by its blocks: blocks to "
                f"{result.blocks_to:%Y-%m}, the fund from {result.own_from:%Y-%m}",
            )
        )
        notes.append(
            _SPLICE_NOTE.format(
                key=spec.key,
                own_from=result.own_from,
                blocks=spec.against_text,
                blocks_to=result.blocks_to,
            )
        )
    return out, splices, notes


@dataclass(frozen=True)
class RunData:
    """A run's own series, read and continued, with every dataset it loaded (design note 22.5)."""

    own: tuple[BuildingBlock, ...]
    datasets: dict[str, Dataset]
    notes: tuple[str, ...]


def run_data(
    context: RunContext,
    blocks: tuple[str, ...],
    own: tuple[Own, ...],
    *,
    currency: str,
    real: bool,
    kind: str,
    extra: tuple[str, ...] = (),
) -> RunData:
    """Read the own series, load what the blocks and they need, and continue them by blocks.

    The steps of ``history_lab``, shared by the labs of design note 22.5: each own series from
    its file (its unfinished last month left out), the source files of the blocks, of the FX
    rates its currency needs and of the blocks that continue it, then :func:`splice_own`.
    ``notes`` are the own-series notices (empty without own series); ``extra`` names datasets
    the caller needs as well.
    """
    funds, cut_notes = own_blocks(context, own)
    needed = needed_datasets(blocks, currency=currency, real=real, own=funds)
    needed = sorted({*needed, *splice_datasets(own, funds), *extra})
    if funds:
        currencies = sorted({o.currency for o in funds})
        missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", kind)
    datasets = {d: load(context.inputs[INPUT_OF[d]], d) for d in needed}
    funds, _, splice_notes = splice_own(own, funds, datasets, currency)
    notes = (OWN_NOTICE, _OWN_LAB_NOTICE, *cut_notes, *splice_notes) if own else ()
    return RunData(tuple(funds), datasets, notes)


def interpolated_years(
    history: BlockHistory, datasets: Mapping[str, Dataset]
) -> dict[str, list[int]]:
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


def block_notices(
    history: BlockHistory,
    datasets: Mapping[str, Dataset],
    interpolated: Mapping[str, list[int]],
    *,
    own: bool,
    cut_notes: list[str],
    compared: bool = False,
    splice_notes: list[str] | None = None,
) -> list[str]:
    """Return the notices every building-block run carries (the advice line is the caller's)."""
    notice = [_NOTICE]
    if any(b.id.startswith("euro_gov_") for b in history.blocks):
        notice.append(_BOND_NOTICE)
    if any(b.id.startswith("german_gov_") for b in history.blocks):
        notice.extend((_GERMAN_BOND_NOTICE, _BUNDESBANK_NOTICE))
    if any(b.id.startswith(("us_gov_", "uk_gov_", "swiss_gov_")) for b in history.blocks):
        notice.append(_FOREIGN_BOND_NOTICE)
    if any(b.id.startswith(("belgium_gov_", "japan_gov_")) for b in history.blocks):
        notice.append(_PAR_BOND_NOTICE)
    if any(b.id.startswith("us_tips_") for b in history.blocks):
        notice.append(_TIPS_NOTICE)
    if any(b.id == "gold_implied" for b in history.blocks):
        notice.append(_GOLD_NOTICE)
    used = {d for b in history.blocks for d in b.datasets} | set(datasets)
    notice.extend(text for dataset, text in _CENTRAL_BANK_NOTICES.items() if dataset in used)
    notice.extend(_bls_notices(history, datasets))
    general = [b for b in history.blocks if b.deflator is None]
    if history.real and general:
        index = PRICE_INDICES[real_currency(general, history.currency)]
        if index is not PRICE_INDICES["EUR"]:  # euro runs keep their notice unchanged
            notice.append(f"Real terms are deflated by {index.name}, month by month.")
    notice.extend(_unfinished_notice(history, datasets))
    if JST_DATASET in datasets:
        notice.append(_JST_NOTICE)
        notice.extend(
            f"{name}: years interpolated by JST in the window: {' '.join(map(str, years))}."
            for name, years in interpolated.items()
            if years
        )
    if own:
        notice.append(OWN_NOTICE)
        notice.extend(cut_notes)
        notice.extend(splice_notes or [])
    if compared:
        notice.append(_AGAINST_NOTICE)
    return notice


def _bls_notices(history: BlockHistory, datasets: Mapping[str, Dataset]) -> list[str]:
    """Return the Bureau's citation with the date of access, and October 2025 if the run has it."""
    parts = [datasets[name] for name in CPI_DATASETS if name in datasets]
    if not parts:
        return []
    retrieved = max(part.provenance.retrieved_at for part in parts)
    out = [
        f"US CPI-U: U.S. Bureau of Labor Statistics, accessed {retrieved:%Y-%m-%d}. {DISCLAIMER}"
    ]
    index = pd.DatetimeIndex(history.returns.index)
    if len(index) and index[0] <= _OCTOBER_2025_LAST and index[-1] >= _OCTOBER_2025_FIRST:
        out.append(_OCTOBER_2025_NOTICE)
    return out


_OCTOBER_2025_FIRST = pd.Timestamp("2025-10-31")
_OCTOBER_2025_LAST = pd.Timestamp("2026-02-28")
"""The months whose US inflation or TIPS return uses the October 2025 value."""


def _unfinished_notice(history: BlockHistory, datasets: Mapping[str, Dataset]) -> list[str]:
    """Name the month after the window when a daily ECB file has only part of it."""
    if history.frequency is Frequency.ANNUAL:
        return []
    following = history.returns.index[-1] + pd.offsets.MonthEnd(1)
    daily = [n for n in datasets if n == FX_DATASET or n.startswith("yc_aaa_spot_")]
    if not any(
        unfinished_month(pd.DatetimeIndex(datasets[n].data.index)) == following for n in daily
    ):
        return []
    return [f"{following:%Y-%m} is not finished in the ECB files and is left out."]


def _file(name: str, dataset: str) -> InputSpec:
    return s.file(
        name,
        f"Source file of {dataset}, from the raw store (qrlab fetch) or downloaded by hand.",
        f"File sorgente di {dataset}, dall'archivio dei dati grezzi (qrlab fetch) o scaricato "
        "a mano.",
        required=False,
    )


def input_specs() -> tuple[InputSpec, ...]:
    """Return the source files and the own-series groups, for a kind's schema."""
    return (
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
    )


BLOCKS_FIELD = s.listing(
    "blocks",
    "The building blocks, in the order of the output columns (may be empty with own series).",
    "I blocchi, nell'ordine delle colonne dei risultati (può essere vuoto con serie tue).",
    s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
    allow_empty=True,
)
CURRENCY_FIELD = Field(
    "currency",
    FieldKind.CURRENCY,
    Help(
        'The currency of the returns (with ECB reference rates), or "native" to keep each block '
        "in its own.",
        'La valuta dei rendimenti (con i cambi di riferimento BCE), o "native" per lasciare ogni '
        "blocco nella sua.",
    ),
    also=(NATIVE,),
)
START_FIELD = s.day(
    "start",
    "Optional first month; absent: the first month all blocks share.",
    "Primo mese facoltativo; se assente, il primo mese comune a tutti i blocchi.",
    required=False,
)
END_FIELD = s.day(
    "end",
    "Optional last month; absent: the last month all blocks share.",
    "Ultimo mese facoltativo; se assente, l'ultimo mese comune a tutti i blocchi.",
    required=False,
)
CANDIDATES_FIELD = s.mapping(
    "candidates",
    "Up to six candidates by name, each a table block = weight adding up to 1.",
    "Fino a sei candidati per nome, ognuno una tabella blocco = peso con somma 1.",
    FieldKind.TEXT,
    s.mapping(
        "weights",
        "The candidate's weight of each block.",
        "Il peso di ogni blocco nel candidato.",
        FieldKind.TEXT,
        s.number("weight", "A block's weight.", "Il peso di un blocco.", unit="fraction"),
    ),
)
_OWN_FIELDS = (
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
        '"total" if the prices include reinvested income (an accumulating fund, gold), '
        'else "price".',
        '"total" se i prezzi includono i proventi reinvestiti (un fondo ad '
        'accumulazione, l\'oro), altrimenti "price".',
        ("price", "total"),
    ),
)
_SHARE = s.number(
    "share", "A block's share.", "La quota di un mattone.", minimum=0.0, open_minimum=True,
    maximum=1.0, unit="fraction",
)  # fmt: skip
_BEFORE_FIELD = s.choice(
    "before",
    'Optional, with against: "blocks" continues the series before the fund\'s first month by '
    "those blocks, with no costs; it needs 36 months of the fund's own.",
    'Facoltativo, con against: "blocks" continua la serie prima del primo mese del fondo con '
    "quei mattoni, senza costi; servono 36 mesi del fondo.",
    ("blocks",),
    required=False,
)
_COMPARED_FIELDS = (
    s.mapping(
        "against",
        "Optional: the blocks the fund is mapped to, block = share adding up to 1, to compare "
        "its returns with theirs (block difference and block tracking error).",
        "Facoltativo: i mattoni a cui è mappato il fondo, mattone = quota con somma 1, per "
        "confrontarne i rendimenti (differenza e tracking error rispetto ai mattoni).",
        FieldKind.TEXT,
        _SHARE,
        required=False,
    ),
    s.number(
        "ter",
        "Optional, with against: the fund's TER, a fraction a year, shown beside the difference.",
        "Facoltativo, con against: il TER del fondo, una frazione l'anno, accanto alla "
        "differenza.",
        minimum=0.0, maximum=MAX_TER, open_maximum=True, unit="fraction", required=False,
    ),
    s.currency(
        "hedged_to",
        "Optional: the currency a hedged share class is hedged to; it is then not compared.",
        "Facoltativo: la valuta di copertura di una classe coperta; allora non è confrontata.",
        required=False,
    ),
)  # fmt: skip


def _own_series_field(fields: tuple[Field, ...], en: str, it: str) -> Field:
    return s.mapping(
        "own_series",
        en,
        it,
        FieldKind.TEXT,
        s.table("series", "One own series.", "Una serie tua.", fields),
        required=False,
    )


OWN_SERIES_COMPARED_FIELD = _own_series_field(
    (*_OWN_FIELDS, *_COMPARED_FIELDS, _BEFORE_FIELD),
    "Per own series key: its column, names, asset class, kind of returns and, optionally, "
    "the blocks to compare it with and to continue it by.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo, tipo di rendimenti e, "
    "facoltativi, i mattoni con cui confrontarla e continuarla.",
)
OWN_SERIES_SPLICED_FIELD = _own_series_field(
    (
        *_OWN_FIELDS,
        s.mapping(
            "against",
            "Optional, with before: the blocks the fund is mapped to, block = share adding up "
            "to 1, that continue it before its first month.",
            "Facoltativo, con before: i mattoni a cui è mappato il fondo, mattone = quota con "
            "somma 1, che lo continuano prima del suo primo mese.",
            FieldKind.TEXT,
            _SHARE,
            required=False,
        ),
        _BEFORE_FIELD,
    ),
    "Per own series key: its column, names, asset class, kind of returns and, optionally, "
    "the blocks that continue it before the fund.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo, tipo di rendimenti e, "
    "facoltativi, i mattoni che la continuano prima del fondo.",
)
OWN_SERIES_EXPOSURE_FIELD = _own_series_field(
    (
        *_OWN_FIELDS,
        s.mapping(
            "against",
            "Optional: what the fund holds, block = share adding up to 1; a shock reaches the "
            "fund through these blocks.",
            "Facoltativo: cosa contiene il fondo, mattone = quota con somma 1; uno shock "
            "raggiunge il fondo attraverso questi mattoni.",
            FieldKind.TEXT,
            _SHARE,
            required=False,
        ),
    ),
    "Per own series key: its column, names, asset class, kind of returns and, optionally, the "
    "blocks it holds, through which it is shocked.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo, tipo di rendimenti e, "
    "facoltativi, i mattoni che contiene, attraverso cui riceve gli shock.",
)
OWN_SERIES_FIELD = _own_series_field(
    _OWN_FIELDS,
    "Per own series key: its column, names, asset class and kind of returns.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo e tipo di rendimenti.",
)
