"""Experiment kind ``risk_report``: portfolio risk from an asset-returns CSV and fixed weights.

Input ``returns``: simple returns, one column per asset (``[parameters.returns_format]``).
``returns_price_type`` declares ``"total_return"`` (dividends included) or ``"price"``
(dividends excluded). It labels the data and changes no number; with ``"price"`` the notice
says that return levels are understated by about the dividend yield.

- **Covariance** (``[parameters.covariance]``: sample, EWMA or Ledoit-Wolf) and the effective
  number of bets.
- **Contributions** of each asset to volatility, historical ES and normal ES; each sums to the
  portfolio figure.
- **VaR and ES** of the portfolio's returns, per period, at ``confidence``: historical, normal,
  Cornish-Fisher and filtered historical simulation (EWMA filter, ``[parameters.filtered]``).
  Cornish-Fisher is left empty, with the reason, when its expansion is not a quantile.
- **VaR backtest** (``[parameters.backtest]``): one-step forecasts from the ``window`` returns
  before each date with the chosen ``model``, then Kupiec and Christoffersen tests.
  ``traffic_light`` gives the Basel zone (design note 19.1) of the losses beyond the VaR, over
  all the forecasts and, with more than 250, over the latest 250.
- **ES backtest**, only with the optional ``expected_shortfall`` in ``[parameters.backtest]``
  (design note 19.1): Acerbi and Székely's Z1 and Z2 on the same forecasts, with p-values from
  ``draws`` simulated histories seeded by ``seed``. ``es_backtest`` gives both tests, and
  ``var_backtest`` gains each date's ES. Without it nothing is simulated.
- **Extreme value theory**, only with the optional ``[parameters.evt]`` (design note 16.1): a
  generalised Pareto tail above the stated ``threshold_quantile`` of the losses, fitted on the
  returns (``evt``) and on the returns standardised by the EWMA filter (``evt_filtered``, scaled
  back by the next period's volatility). The VaR and ES table gains both rows with their
  standard errors; ``evt_tail`` gives the fits, ``evt_stability`` the fit at threshold
  quantiles from 0.80 to 0.98 and ``evt_mean_excess`` the mean excess over each threshold; the
  backtest ``model`` may be ``evt`` or ``evt_filtered``. Without the table the report is as
  before.
- **GARCH volatility**, only with the optional ``[parameters.garch]`` (design note 16.2): a
  GARCH or GJR-GARCH fit on the portfolio's returns with its robust standard errors and
  diagnostics. The VaR and ES table gains ``garch`` (parametric), ``garch_filtered_historical``
  and, with ``[parameters.evt]``, ``evt_garch`` (McNeil and Frey); ``garch_fit``,
  ``garch_diagnostics`` and ``garch_volatility`` are added; the backtest ``model`` may be any of
  the three, re-estimated every ``refit_every`` forecasts.
- **Copulas**, only with the optional ``[parameters.copula]`` (design note 16.3): the stated
  families fitted to the ranks of the returns or of each asset's GARCH residuals
  (``margins``). ``copula_fit`` gives each family's parameters, standard errors, likelihood and
  AIC (or why it was not fitted); ``copula_correlation`` the elliptical families' matrices;
  ``copula_tail`` each pair's Kendall's tau, its joint crash at ``tail_quantile`` (both in
  their worst ``q``) counted in the data and implied by each family, and each family's tail
  dependence. The headline numbers are the counted and the Gaussian joint crash of the pair
  with the highest Kendall's tau.
- **Regimes**, only with the optional ``[parameters.regimes]`` (design note 16.4): a two- or
  three-state Markov-switching normal model of the log returns of the portfolio or of every
  asset jointly (``series``), from the deterministic starts and ``starts`` random ones seeded
  by ``seed``. ``regime_fit`` gives the portfolio's mean and volatility in each regime, its
  expected duration and long-run share; ``regime_moments`` (and, for several assets,
  ``regime_correlations``) each series'; ``regime_transition`` the transition probabilities;
  ``regime_probabilities`` the smoothed and filtered probability of each regime per period;
  ``regime_comparison`` the likelihood, AIC and BIC against one regime. The headline numbers
  are the latest filtered probability of the most turbulent regime and the BIC gain.

Risk measured on the whole history is descriptive; the VaR backtest uses only past data for
each forecast and is tagged ``out_of_sample``.

**From the owner's price files** (design note 22.5, step 22.5b): instead of ``returns``, the
own series of ``[inputs.own_series]``, ``[inputs.own_series_mapping]`` and
``[parameters.own_series.<key>]``, declared as in the labs, and ``[parameters.prices]``: the
``frequency`` (daily, weekly or monthly), the ``currency`` (an ECB code, or native when every
file shares one) and ``repeated_prices`` (keep or drop a day repeating the previous price).
The returns are built by :func:`qrlab.blocks.aligned_returns` on the days every file holds,
converted at the ECB rate of the same day (input ``ecb_fx``). ``returns_format`` and
``returns_price_type`` are then left out: the price type is ``price`` when any series says
``returns = "price"``. A ``coverage`` table gives each file's dates, rows used, repeated
prices, weekend rows, longest gap, price type and currency.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.blocks import FX_DATASET, NATIVE, Aligned, PriceFile, aligned_returns
from qrlab.blocks.aligned import FREQUENCIES, REPEATED
from qrlab.core.calendar import require_periods_per_year
from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.data.user_csv import PriceType
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as f
from qrlab.experiments.kinds._frames import (
    COPULA_FIT_COLUMNS,
    copula_row,
    covariance_spec,
    estimate_covariance,
    price_type,
    read_returns,
    regime_frames,
    returns_format,
    returns_notice,
    weights,
)
from qrlab.experiments.kinds._params import boolean, choice, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.risk import historical_es, historical_var, parametric_es, parametric_var
from qrlab.risk.copula import FAMILIES as COPULA_FAMILIES
from qrlab.risk.copula import (
    CopulaFit,
    empirical_joint_crash,
    fit_copula,
    kendall_tau,
    pseudo_observations,
)
from qrlab.risk.dcc import fit_dcc
from qrlab.risk.decomposition import (
    effective_number_of_bets,
    historical_es_contributions,
    normal_es_contributions,
    volatility_contributions,
)
from qrlab.risk.es_backtest import (
    MIN_DRAWS,
    TailLaw,
    cornish_fisher_tail_law,
    es_backtest,
    evt_tail_law,
    filtered_historical_tail_law,
    garch_filtered_historical_tail_law,
    garch_tail_law,
    garch_tail_laws,
    historical_tail_law,
    normal_tail_law,
    rolling_tail_laws,
)
from qrlab.risk.evt import (
    MIN_EXCEEDANCES,
    THRESHOLD_QUANTILES,
    Evt,
    evt_stability,
    evt_var_es,
    filtered_evt,
    mean_excess,
)
from qrlab.risk.garch import (
    DISTRIBUTIONS,
    MEANS,
    MIN_OBSERVATIONS,
    MODELS,
    GarchFit,
    GarchSpec,
    fit_garch,
    garch_diagnostics,
    garch_evt,
    garch_filtered_historical,
    garch_var_es,
)
from qrlab.risk.regimes import REGIMES as REGIME_COUNTS
from qrlab.risk.regimes import fit_regimes
from qrlab.risk.var_backtest import BASEL_CONFIDENCE, traffic_light, var_backtest
from qrlab.risk.var_methods import cornish_fisher, filtered_historical

# Design note 10.2: this kind writes no HTML report, so its notice is the only place that says
# what the numbers are and that they are not advice.
CAVEATS = "Risk estimates from past returns under the stated model. Future losses can be larger."

ZONES_CAVEAT = (
    "The traffic-light zones apply Basel's rule for daily VaR at 99 % to whatever frequency and "
    "confidence this report uses."
)

ES_CAVEAT = (
    "The expected-shortfall p-values take each forecast as given and the dates as independent; a "
    "large one does not show that the ES is right."
)

ES_TAIL_CAVEAT = (
    "Each ES here averages the worst {count} returns of its window, which makes it too small on "
    "average, the more so the fewer they are, and Z1 then rejects more often than its level."
)

EVT_CAVEAT = (
    "Extreme value theory extrapolates a fitted tail beyond the data; its standard errors show "
    "how uncertain that is."
)

GARCH_CAVEAT = (
    "GARCH volatility is estimated by maximum likelihood; the p-values of its diagnostics are "
    "approximate."
)

DCC_CAVEAT = (
    "DCC correlations are estimated in two steps; the standard errors of a and b ignore the "
    "first step and so understate the uncertainty, and the gain over constant correlations has "
    "no p-value."
)

COPULA_CAVEAT = (
    "Copulas are fitted to ranks; their standard errors treat the ranks as known and so "
    "understate the uncertainty (in simulations about 1.3 times for the Gaussian and the t, "
    "twice for Clayton). A joint crash is counted from few events: their number is given."
)

COPULA_RETURNS_CAVEAT = (
    "The copula is fitted to raw returns: volatility that clusters makes assets look more "
    'dependent in the tails than they are; margins = "garch" removes it first.'
)

REGIMES_CAVEAT = (
    "Regimes are fitted in sample and are easy to overfit: the BIC weighs their extra "
    "parameters, and no p-value is given for the number of regimes, since the usual one does not "
    "hold; their standard errors come from the observed information."
)

__all__ = [
    "BACKTEST_MODELS",
    "COPULA_MARGINS",
    "COPULA_MAX_QUANTILE",
    "EVT_MODELS",
    "EVT_QUANTILES",
    "GARCH_MODELS",
    "KIND",
    "REGIME_SERIES",
    "SCHEMA",
]

BACKTEST_MODELS = ("historical", "normal", "cornish_fisher", "filtered_historical")
ZONE_DAYS = 250
"""Basel's backtest looks at the latest 250 days: they get a zone of their own."""
EVT_MODELS = ("evt", "evt_filtered")
"""Backtest models that need ``[parameters.evt]``."""
EVT_QUANTILES = tuple(round(0.80 + 0.01 * i, 2) for i in range(19))
"""Threshold quantiles of the stability and mean-excess tables: 0.80 to 0.98."""
GARCH_MODELS = ("garch", "garch_filtered_historical", "evt_garch")
"""Backtest models that need ``[parameters.garch]`` (``evt_garch`` also ``[parameters.evt]``)."""
COPULA_MARGINS = ("garch", "returns")
"""What the copula is fitted to: the ranks of each asset's GARCH residuals or of its returns."""
COPULA_MAX_QUANTILE = 0.25
REGIME_SERIES = ("portfolio", "assets")
"""What the regimes are fitted to: the portfolio's log return, or every asset's jointly."""
"""The highest level of the joint-crash check: beyond it, it is no longer a tail."""

_PARAMETERS = (
    "weights",
    "covariance",
    "confidence",
    "periods_per_year",
    "filtered",
    "backtest",
)
_OPTIONAL = (
    "evt", "garch", "copula", "regimes", "returns_format", "returns_price_type", "own_series",
    "prices",
)  # fmt: skip
_PRICES_KEYS = {"frequency", "currency", "repeated_prices"}
_FILE_KEYS = ("returns_format", "returns_price_type")
_GARCH_KEYS = {"model", "distribution", "mean", "diagnostic_lags", "refit_every", "dcc"}


@dataclass(frozen=True)
class _Evt:
    threshold_quantile: float
    min_exceedances: int


@dataclass(frozen=True)
class _Garch:
    spec: GarchSpec
    diagnostic_lags: int
    refit_every: int
    dcc: bool


@dataclass(frozen=True)
class _Copula:
    families: tuple[str, ...]  # in the order of qrlab.risk.copula.FAMILIES
    margins: str
    tail_quantile: float


@dataclass(frozen=True)
class _Regimes:
    regimes: int
    starts: int
    series: str
    seed: int


@dataclass(frozen=True)
class _EsTests:
    draws: int
    seed: int


@dataclass(frozen=True)
class _Prices:
    frequency: str
    currency: str
    repeated: str


@dataclass(frozen=True)
class _Parameters:
    returns_format: Mapping[str, str] | None  # None: the returns come from own series
    returns_price_type: PriceType
    weights: Mapping[str, object]
    covariance: Mapping[str, object]
    confidence: float
    periods_per_year: int
    filtered_decay: float
    filtered_warmup: int
    window: int
    model: str
    es_tests: _EsTests | None = None
    evt: _Evt | None = None
    garch: _Garch | None = None
    copula: _Copula | None = None
    regimes: _Regimes | None = None
    own: tuple[b.Own, ...] = ()
    prices: _Prices | None = None


def _parse_source(
    parameters: Mapping[str, object],
) -> tuple[Mapping[str, str] | None, PriceType, tuple[b.Own, ...], _Prices | None]:
    """Read where the returns come from: a returns file, or own series (design note 22.5)."""
    if "own_series" not in parameters:
        missing = [k for k in _FILE_KEYS if k not in parameters]
        if missing:
            raise ValidationError(
                f"[parameters] needs {missing} for a returns file, or own_series and prices "
                "for price files"
            )
        if "prices" in parameters:
            raise ValidationError("prices goes with own_series: the returns file needs neither")
        return returns_format(parameters), price_type(parameters, "returns_price_type"), (), None
    given = [k for k in _FILE_KEYS if k in parameters]
    if given:
        raise ValidationError(
            f"with own_series the returns are built from the price files: leave {given} out"
        )
    if "prices" not in parameters:
        raise ValidationError("own_series need [parameters.prices]: frequency, currency, "
                              "repeated_prices")  # fmt: skip
    spec = table(parameters, "prices", required=_PRICES_KEYS, optional=set())
    prices = _Prices(
        frequency=choice(spec, "frequency", set(FREQUENCIES)),
        currency=text(spec, "currency"),
        repeated=choice(spec, "repeated_prices", set(REPEATED)),
    )
    if prices.currency != NATIVE and (len(prices.currency) != 3 or not prices.currency.isupper()):
        raise ValidationError(f"prices.currency must be an ISO code or {NATIVE!r}")
    own = b.parse_own(parameters)
    kind = PriceType.TOTAL_RETURN if all(o.total for o in own) else PriceType.PRICE
    return None, kind, own, prices


def _parse_garch(parameters: Mapping[str, object]) -> _Garch | None:
    if "garch" not in parameters:
        return None
    garch = table(parameters, "garch", required=_GARCH_KEYS, optional=set())
    spec = GarchSpec(
        choice(garch, "model", set(MODELS)),
        choice(garch, "distribution", set(DISTRIBUTIONS)),
        choice(garch, "mean", set(MEANS)),
    )
    return _Garch(spec, whole(garch, "diagnostic_lags", minimum=1),
                  whole(garch, "refit_every", minimum=1), boolean(garch, "dcc"))  # fmt: skip


def _parse_copula(
    parameters: Mapping[str, object], garch: _Garch | None, assets: int
) -> _Copula | None:
    if "copula" not in parameters:
        return None
    copula = table(parameters, "copula", required={"families", "margins", "tail_quantile"},
                   optional=set())  # fmt: skip
    raw = copula["families"]
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) for x in raw):
        raise ValidationError(
            f"copula.families must be a non-empty list of names from {list(COPULA_FAMILIES)}"
        )
    unknown = sorted(set(raw) - set(COPULA_FAMILIES))
    if unknown:
        raise ValidationError(
            f"copula.families: unknown {unknown}; the families are {list(COPULA_FAMILIES)}"
        )
    if len(set(raw)) != len(raw):
        raise ValidationError("copula.families names a family twice")
    margins = choice(copula, "margins", set(COPULA_MARGINS))
    if margins == "garch" and garch is None:
        raise ValidationError(
            'copula.margins = "garch" needs [parameters.garch]: the residuals come from its fits'
        )
    quantile = number(copula, "tail_quantile")
    if not 0.0 < quantile <= COPULA_MAX_QUANTILE:
        raise ValidationError(
            f"copula.tail_quantile must be above 0 and at most {COPULA_MAX_QUANTILE}, e.g. 0.05"
        )
    if assets < 2:
        raise ValidationError("a copula needs at least two assets: dependence needs a pair")
    return _Copula(tuple(f for f in COPULA_FAMILIES if f in raw), margins, quantile)


def _parse_regimes(parameters: Mapping[str, object]) -> _Regimes | None:
    if "regimes" not in parameters:
        return None
    spec = table(parameters, "regimes", required={"regimes", "starts", "series", "seed"},
                 optional=set())  # fmt: skip
    count = whole(spec, "regimes", minimum=2)
    if count not in REGIME_COUNTS:
        raise ValidationError(f"regimes.regimes must be 2 or 3, got {count}")
    series = choice(spec, "series", set(REGIME_SERIES))
    return _Regimes(count, whole(spec, "starts", minimum=0), series, whole(spec, "seed", minimum=0))


def _check_garch(garch: _Garch | None, evt: _Evt | None, model: str, window: int) -> None:
    if model not in GARCH_MODELS:
        return
    if garch is None:
        raise ValidationError(f"backtest model {model!r} needs [parameters.garch]")
    if model == "evt_garch" and evt is None:
        raise ValidationError("backtest model 'evt_garch' needs [parameters.evt] too")
    if window < MIN_OBSERVATIONS:
        raise ValidationError(
            f"a backtest window of {window} is too short for a GARCH fit; it needs at least "
            f"{MIN_OBSERVATIONS} returns"
        )
    if model == "evt_garch":
        assert evt is not None
        exceedances = math.floor(window * (1.0 - evt.threshold_quantile) + 1e-9)
        if exceedances < evt.min_exceedances:
            raise ValidationError(
                f"a backtest window of {window} gives {exceedances} exceedances per forecast "
                f"with model 'evt_garch'; evt.min_exceedances is {evt.min_exceedances}"
            )


def _parse_evt(parameters: Mapping[str, object]) -> _Evt | None:
    if "evt" not in parameters:
        return None
    evt = table(parameters, "evt", required={"threshold_quantile", "min_exceedances"},
                optional=set())  # fmt: skip
    low, high = THRESHOLD_QUANTILES
    quantile = number(evt, "threshold_quantile")
    if not low <= quantile <= high:
        raise ValidationError(f"evt.threshold_quantile must be between {low} and {high}")
    return _Evt(quantile, whole(evt, "min_exceedances", minimum=MIN_EXCEEDANCES))


def _check_evt(evt: _Evt | None, confidence: float, model: str, window: int, warmup: int) -> None:
    if evt is None:
        if model in EVT_MODELS:
            raise ValidationError(f"backtest model {model!r} needs [parameters.evt]")
        return
    if not confidence > evt.threshold_quantile:
        raise ValidationError(
            f"confidence {confidence} must be above evt.threshold_quantile "
            f"{evt.threshold_quantile}: the tail model speaks only beyond its threshold"
        )
    if model in EVT_MODELS:
        fitted = window - warmup if model == "evt_filtered" else window
        exceedances = math.floor(fitted * (1.0 - evt.threshold_quantile) + 1e-9)
        if exceedances < evt.min_exceedances:
            raise ValidationError(
                f"a backtest window of {window} gives {exceedances} exceedances per forecast "
                f"with model {model!r}; evt.min_exceedances is {evt.min_exceedances}"
            )


def _parse_es_tests(backtest: Mapping[str, object]) -> _EsTests | None:
    if "expected_shortfall" not in backtest:
        return None
    tests = table(backtest, "expected_shortfall", required={"draws", "seed"}, optional=set())
    return _EsTests(whole(tests, "draws", minimum=MIN_DRAWS), whole(tests, "seed", minimum=0))


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters, required=set(_PARAMETERS), optional=set(_OPTIONAL), where="[parameters]"
    )
    source, declared, own, prices = _parse_source(parameters)
    confidence = number(parameters, "confidence")
    if not 0.5 < confidence < 1.0:
        raise ValidationError("confidence must be in (0.5, 1), e.g. 0.99")
    filtered = table(parameters, "filtered", required={"decay", "warmup"}, optional=set())
    backtest = table(
        parameters, "backtest", required={"window", "model"}, optional={"expected_shortfall"}
    )
    weights_value = parameters["weights"]
    if not isinstance(weights_value, dict) or not weights_value:
        raise ValidationError("weights must be a non-empty table of asset = weight")
    evt = _parse_evt(parameters)
    garch = _parse_garch(parameters)
    if garch is not None and garch.dcc and len(weights_value) < 2:
        raise ValidationError("garch.dcc needs at least two assets: correlations need a pair")
    model = choice(backtest, "model", set(BACKTEST_MODELS + EVT_MODELS + GARCH_MODELS))
    window = whole(backtest, "window", minimum=2)
    warmup = whole(filtered, "warmup", minimum=1)
    if model == "filtered_historical" and window <= warmup:
        raise ValidationError(
            f"backtest model 'filtered_historical' needs a window longer than filtered.warmup "
            f"({warmup}), got {window}"
        )
    _check_evt(evt, confidence, model, window, warmup)
    _check_garch(garch, evt, model, window)
    copula = _parse_copula(parameters, garch, len(weights_value))
    regimes = _parse_regimes(parameters)
    return _Parameters(
        returns_format=source,
        returns_price_type=declared,
        weights=weights_value,
        covariance=covariance_spec(parameters),
        confidence=confidence,
        periods_per_year=whole(parameters, "periods_per_year", minimum=1),
        filtered_decay=number(filtered, "decay"),
        filtered_warmup=warmup,
        window=window,
        model=model,
        es_tests=_parse_es_tests(backtest),
        evt=evt,
        garch=garch,
        copula=copula,
        regimes=regimes,
        own=own,
        prices=prices,
    )


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    groups = sorted(n for n in given if n.split(".", 1)[0] in b.GROUPS)
    if not parameters.own:
        if "returns" not in given:
            raise ValidationError("[inputs] for risk_report: give returns, or own series")
        if groups or "ecb_fx" in given:
            raise ValidationError(
                "[inputs] for risk_report: a returns file needs no own series or ECB rates: "
                f"got {groups or ['ecb_fx']}"
            )
        return
    if "returns" in given:
        raise ValidationError(
            "[inputs] for risk_report: give either a returns file or own series, not both"
        )
    b.check_inputs([], given, parameters.own, "risk_report")


def _from_prices(context: RunContext, p: _Parameters) -> tuple[pd.DataFrame, Aligned]:
    """Build the returns from the own series' price files (design note 22.5)."""
    assert p.prices is not None
    read = {spec.key: b.own_prices(context, spec) for spec in p.own}
    files = {
        key: PriceFile(item.prices, item.currency, item.price_type.value)
        for key, item in read.items()
    }
    target = p.prices.currency
    if target == NATIVE:
        target = files[p.own[0].key].currency
    fx = None
    if any(item.currency != target for item in files.values()):
        if "ecb_fx" not in context.inputs:
            currencies = sorted({item.currency for item in files.values()})
            raise ValidationError(
                f"[inputs] for risk_report: the own series (in {currencies}) need ['ecb_fx'] "
                f"to be shown in {target}"
            )
        fx = b.load(context.inputs["ecb_fx"], FX_DATASET).data
    aligned = aligned_returns(files, frequency=p.prices.frequency, repeated=p.prices.repeated,
                              currency=p.prices.currency, fx=fx)  # fmt: skip
    return aligned.returns, aligned


def _prices_notice(p: _Parameters, aligned: Aligned) -> str:
    """Say what the returns built from price files leave out, and what that does to the risk."""
    assert p.prices is not None
    coverage = aligned.coverage
    currency = p.prices.currency
    if currency == NATIVE:
        currency = str(coverage["currency"].iloc[0])
    parts = [
        f"Returns built from the owner's price files, {p.prices.frequency}, in {currency}, on "
        f"the {aligned.common_days} days every file holds, from {aligned.first_common} to "
        f"{aligned.last_common}. Outside that span {aligned.outside_span} days of the longer "
        f"files are left out; inside it {aligned.lost_to_calendars} days held by some files "
        "only are left out, and nothing is filled, so a return spans a gap for every series "
        "alike."
    ]
    if coverage["converted"].astype(bool).any():
        parts.append(
            f"Files in another currency are converted at the ECB reference rate of the same day "
            f"({aligned.lost_to_fx} common days without a rate were left out); the rate is set "
            "at 14:10 CET, at another time than a NAV or a close."
        )
    if p.prices.frequency == "daily" and (len(coverage) > 1 or coverage["converted"].any()):
        parts.append(
            "Prices struck at different times (fund valuation points, exchanges, the ECB rate) "
            "understate daily correlations and so overstate diversification; weekly returns "
            "are less affected."
        )
    repeated = int(coverage["repeated_prices"].sum())
    if p.prices.repeated == "drop" and repeated:
        parts.append(f"{repeated} days repeating the previous price were dropped, so the next "
                     "return spans both days.")  # fmt: skip
    elif repeated:
        parts.append(f"{repeated} days repeat the previous price and are kept as zero returns, "
                     "which understate volatility.")  # fmt: skip
    priced = [o.key for o in p.own if not o.total]
    if priced:
        parts.append(f"{', '.join(priced)}: price returns leave the dividends out and drop on "
                     "each ex-date, which a VaR backtest reads as losses.")  # fmt: skip
    if aligned.last_cut:
        period = "week" if p.prices.frequency == "weekly" else "month"
        parts.append(f"The last {period} is still running and is left out.")
    return " ".join(parts)


def _evt_model(p: _Parameters, name: str) -> Callable[[pd.Series], Evt]:
    assert p.evt is not None  # checked by _parse
    settings = {
        "confidence": p.confidence,
        "threshold_quantile": p.evt.threshold_quantile,
        "min_exceedances": p.evt.min_exceedances,
    }
    if name == "evt":
        return lambda r: evt_var_es(r, **settings)  # type: ignore[arg-type]
    return lambda r: filtered_evt(
        r,
        decay=p.filtered_decay,
        warmup=p.filtered_warmup,
        **settings,  # type: ignore[arg-type]
    )


def _tail_model(p: _Parameters) -> Callable[[pd.Series], TailLaw]:
    confidence = p.confidence
    if p.model == "historical":
        return lambda r: historical_tail_law(r, confidence=confidence)
    if p.model == "normal":
        return lambda r: normal_tail_law(r, confidence=confidence)
    if p.model == "cornish_fisher":
        return lambda r: cornish_fisher_tail_law(r, confidence=confidence)
    if p.model == "filtered_historical":
        return lambda r: filtered_historical_tail_law(
            r, confidence=confidence, decay=p.filtered_decay, warmup=p.filtered_warmup
        )
    model = _evt_model(p, p.model)
    return lambda r: evt_tail_law(model(r), confidence=confidence, location=0.0)


def _garch_evt(p: _Parameters) -> Callable[[GarchFit], Evt]:
    assert p.evt is not None  # checked by _parse
    evt = p.evt
    return lambda f: garch_evt(f, confidence=p.confidence,
                               threshold_quantile=evt.threshold_quantile,
                               min_exceedances=evt.min_exceedances)  # fmt: skip


_Risk = tuple[float, float, float, float, str]  # VaR, ES, their standard errors, a note


def _garch_model(p: _Parameters, name: str) -> Callable[[GarchFit], _Risk]:
    """Return how a GARCH fit gives VaR, ES, their standard errors and a note."""
    confidence = p.confidence
    if name == "garch":
        return lambda f: (*garch_var_es(f, confidence=confidence), math.nan, math.nan, "")
    if name == "garch_filtered_historical":
        return lambda f: (*garch_filtered_historical(f, confidence=confidence), math.nan,
                          math.nan, "")  # fmt: skip
    model = _garch_evt(p)

    def tail(f: GarchFit) -> _Risk:
        result = model(f)
        return result.var, result.es, result.se_var, result.se_es, result.note

    return tail


def _garch_tables(p: _Parameters, portfolio: pd.Series) -> dict[str, pd.DataFrame]:
    """Return the GARCH rows of the VaR and ES table, and the tables of the fit."""
    assert p.garch is not None
    methods = GARCH_MODELS if p.evt is not None else GARCH_MODELS[:2]
    nan_row = {"var": math.nan, "es": math.nan, "se_var": math.nan, "se_es": math.nan}
    try:
        fit = fit_garch(portfolio, p.garch.spec)
    except (ValidationError, UndefinedMetricError) as exc:  # reported, as for Cornish-Fisher
        rows = {method: {**nan_row, "note": str(exc)} for method in methods}
        empty = pd.DataFrame(index=pd.Index([], name="series"))
        return {
            "rows": pd.DataFrame.from_dict(rows, orient="index"),
            "garch_fit": empty,
            "garch_diagnostics": empty,
            "garch_volatility": pd.DataFrame(index=pd.DatetimeIndex([], name="date")),
        }
    rows = {}
    for method in methods:
        try:
            var, es, se_var, se_es, note = _garch_model(p, method)(fit)
        except (ValidationError, UndefinedMetricError) as exc:
            rows[method] = {**nan_row, "note": str(exc)}
            continue
        notes = "; ".join(n for n in (*fit.notes, note) if n)
        rows[method] = {"var": var, "es": es, "se_var": se_var, "se_es": se_es, "note": notes}
    annual = math.sqrt(p.periods_per_year)
    row: dict[str, object] = {}
    for name in fit.spec.names:
        row[name] = fit.params[name]
        row[f"se_{name}"] = fit.std_errors[name]
    row |= {
        "persistence": fit.persistence,
        "half_life": fit.half_life,
        "long_run_volatility_annual": fit.long_run_volatility * annual,
        "next_volatility": fit.next_volatility,
        "loglik": fit.loglik,
        "observations": fit.n,
        "note": "; ".join(fit.notes),
    }
    fit_frame = pd.DataFrame([row], index=pd.Index(["portfolio"], name="series"))
    volatility = (fit.volatility * annual).rename("volatility_annual").to_frame()
    volatility.index.name = "date"
    return {
        "rows": pd.DataFrame.from_dict(rows, orient="index"),
        "garch_fit": fit_frame,
        "garch_diagnostics": garch_diagnostics(fit, lags=p.garch.diagnostic_lags).set_index(
            "series"
        ),
        "garch_volatility": volatility,
    }


def _dcc_tables(
    p: _Parameters, returns: pd.DataFrame, w: pd.Series
) -> tuple[dict[str, pd.DataFrame], float | None]:
    """Return the DCC tables (each asset's GARCH row too) and the portfolio volatility it implies.

    A fit that cannot be made leaves the tables empty, its reason in ``dcc_fit`` (as for EVT).
    """
    assert p.garch is not None
    try:
        fit = fit_dcc(returns, p.garch.spec)
    except (ValidationError, UndefinedMetricError) as exc:
        reason = pd.DataFrame([{"note": str(exc)}], index=pd.Index(["dcc"], name="model"))
        empty = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        none = pd.DataFrame(index=pd.Index([], name="asset"))
        return {"dcc_fit": reason, "dcc_correlations": empty, "dcc_forecast": none,
                "assets": pd.DataFrame()}, None  # fmt: skip
    annual = math.sqrt(p.periods_per_year)
    assets = {}
    for name, garch in fit.fits.items():
        row: dict[str, object] = {}
        for key in garch.spec.names:
            row[key] = garch.params[key]
            row[f"se_{key}"] = garch.std_errors[key]
        row |= {
            "persistence": garch.persistence,
            "half_life": garch.half_life,
            "long_run_volatility_annual": garch.long_run_volatility * annual,
            "next_volatility": garch.next_volatility,
            "loglik": garch.loglik,
            "observations": garch.n,
            "note": "; ".join(garch.notes),
        }
        assets[name] = row
    summary = {
        "a": fit.a,
        "se_a": fit.std_errors["a"],
        "b": fit.b,
        "se_b": fit.std_errors["b"],
        "persistence": fit.persistence,
        "loglik": fit.loglik,
        "loglik_constant": fit.loglik_constant,
        "gain": fit.gain,
        "observations": len(fit.index),
        "note": "; ".join(fit.notes),
    }
    correlations = fit.pair_correlations()
    correlations.index.name = "date"
    forecast = fit.next_correlation
    forecast.index.name = "asset"
    weights_map = {str(k): float(v) for k, v in w.items()}
    volatility = fit.portfolio_volatility(weights_map) * annual
    return {
        "dcc_fit": pd.DataFrame([summary], index=pd.Index(["dcc"], name="model")),
        "dcc_correlations": correlations,
        "dcc_forecast": forecast,
        "assets": pd.DataFrame.from_dict(assets, orient="index"),
    }, volatility


def _copula_tables(
    p: _Parameters, returns: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Return the copula tables and the headline numbers of the most dependent pair.

    A family that cannot be fitted leaves its reason in ``copula_fit`` (as for DCC); if the
    ranks themselves cannot be made (a GARCH margin that does not fit), every family does.
    """
    c = p.copula
    assert c is not None
    names = [str(column) for column in returns.columns]
    pairs = list(itertools.combinations(names, 2))
    index = pd.Index([f"{a} / {b}" for a, b in pairs], name="pair")
    u: pd.DataFrame | None = None
    try:
        data = returns
        if c.margins == "garch":
            assert p.garch is not None  # checked by _parse
            spec = p.garch.spec
            data = pd.DataFrame({n: fit_garch(returns[n], spec).standardised for n in names})
        u = pseudo_observations(data)
    except (ValidationError, UndefinedMetricError) as exc:
        reason = str(exc)
    rows: dict[str, dict[str, object]] = {}
    fits: dict[str, CopulaFit] = {}
    for family in c.families:
        if u is None:
            rows[family] = {"note": reason}
            continue
        try:
            fits[family] = fit_copula(u, family)
        except ValidationError as exc:
            rows[family] = {"note": str(exc)}
            continue
        rows[family] = copula_row(fits[family])
    fit_frame = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=COPULA_FIT_COLUMNS)
    fit_frame.index.name = "family"
    fit_frame["note"] = fit_frame["note"].fillna("")
    for column in ("parameters", "observations"):
        fit_frame[column] = fit_frame[column].astype("Int64")
    tables = {"copula_fit": fit_frame}
    elliptical = [f for f in c.families if f in ("gaussian", "t")]
    if u is None:
        tables["copula_tail"] = pd.DataFrame(index=pd.Index([], name="pair"))
        if elliptical:
            tables["copula_correlation"] = pd.DataFrame(index=pd.Index([], name="pair"))
        return tables, {}
    tau = kendall_tau(u)
    q = c.tail_quantile
    tail: dict[str, dict[str, float]] = {}
    matrix: dict[str, dict[str, float]] = {}
    for (a, z), label in zip(pairs, index, strict=True):
        count = empirical_joint_crash(u[a].to_numpy(), u[z].to_numpy(), q)
        row = {
            "kendall_tau": float(tau.loc[a, z]),  # type: ignore[arg-type]
            "first_below": float(count.below),
            "joint_events": float(count.events),
            "joint_crash_counted": count.probability,
        }
        for family in c.families:
            fit = fits.get(family)
            row[f"joint_crash_{family}"] = math.nan if fit is None else fit.joint_crash(a, z, q)
        for family in c.families:
            fit = fits.get(family)
            row[f"tail_dependence_{family}"] = (
                math.nan if fit is None else fit.tail_dependence(a, z)
            )
        tail[label] = row
        entries: dict[str, float] = {}
        for family in elliptical:
            fit = fits.get(family)
            entries[family] = math.nan if fit is None else fit.rho(a, z)
            if family == "gaussian":
                entries["se_gaussian"] = math.nan if fit is None else fit.std_errors[label]
        matrix[label] = entries
    tail_frame = pd.DataFrame.from_dict(tail, orient="index")
    tail_frame.index.name = "pair"
    for column in ("first_below", "joint_events"):
        tail_frame[column] = tail_frame[column].astype(int)
    tables["copula_tail"] = tail_frame
    if elliptical:
        correlation = pd.DataFrame.from_dict(matrix, orient="index")
        correlation.index.name = "pair"
        tables["copula_correlation"] = correlation
    headline: dict[str, float] = {}
    taus = tail_frame["kendall_tau"].dropna()
    if taus.empty:  # an asset that never moves has no Kendall's tau
        return tables, headline
    closest = str(taus.idxmax())
    counted = float(tail_frame.loc[closest, "joint_crash_counted"])  # type: ignore[arg-type]
    if math.isfinite(counted):
        headline["copula_joint_crash_counted"] = counted
    if "gaussian" in fits:
        gaussian = float(tail_frame.loc[closest, "joint_crash_gaussian"])  # type: ignore[arg-type]
        headline["copula_joint_crash_gaussian"] = gaussian
    return tables, headline


def _regime_tables(
    p: _Parameters, returns: pd.DataFrame, w: pd.Series, portfolio: pd.Series
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Return the regime tables and the headline numbers; a fit not made leaves its reason."""
    r = p.regimes
    assert r is not None
    if r.series == "portfolio":
        data = pd.DataFrame({"portfolio": np.log1p(portfolio.to_numpy())}, index=portfolio.index)
        weights = np.array([1.0])
    else:
        data = pd.DataFrame(np.log1p(returns.to_numpy()), index=returns.index,
                            columns=returns.columns)  # fmt: skip
        weights = w.reindex(data.columns).to_numpy(dtype=np.float64)
    try:
        fit = fit_regimes(data, regimes=r.regimes, starts=r.starts,
                          rng=np.random.default_rng(r.seed))  # fmt: skip
    except ValidationError as exc:
        reason = pd.DataFrame([{"note": str(exc)}], index=pd.Index(["regimes"], name="regime"))
        return {"regime_fit": reason}, {}
    tables = regime_frames(fit, weights, p.periods_per_year)
    latest = float(fit.filtered.to_numpy()[-1, -1])  # the most turbulent regime, the last day
    gain = fit.bic_one - fit.bic
    return tables, {"regime_turbulent_probability": latest, "regime_bic_gain": gain}


def _garch_tail_model(p: _Parameters) -> Callable[[GarchFit], TailLaw]:
    confidence = p.confidence
    if p.model == "garch":
        return lambda f: garch_tail_law(f, confidence=confidence)
    if p.model == "garch_filtered_historical":
        return lambda f: garch_filtered_historical_tail_law(f, confidence=confidence)
    model = _garch_evt(p)
    return lambda f: evt_tail_law(model(f), confidence=confidence, location=f.params.get("mu", 0.0))


def _forecasts(p: _Parameters, portfolio: pd.Series) -> pd.Series:
    """Return the backtest's one-step forecasts, one tail law per date."""
    if p.model not in GARCH_MODELS:
        return rolling_tail_laws(portfolio, window=p.window, model=_tail_model(p))
    assert p.garch is not None  # checked by _parse
    return garch_tail_laws(portfolio, window=p.window, refit_every=p.garch.refit_every,
                           spec=p.garch.spec, model=_garch_tail_model(p))  # fmt: skip


def _zones(hits: pd.Series, confidence: float) -> pd.DataFrame:
    """Return the Basel zone of all the forecasts and, with more than 250, of the latest."""
    periods = {"all": hits}
    if len(hits) > ZONE_DAYS:
        periods[f"latest_{ZONE_DAYS}"] = hits.iloc[-ZONE_DAYS:]
    rows = {}
    for name, part in periods.items():
        n, count = len(part), int(part.sum())
        row = {"forecasts": n, "exceedances": count, "expected": n * (1.0 - confidence)}
        try:
            light = traffic_light(count, n, confidence=confidence)
        except UndefinedMetricError as exc:  # too few forecasts: reported, not run
            rows[name] = {**row, "cumulative_probability": math.nan, "zone": "",
                          "amber_from": None, "red_from": None, "note": str(exc)}  # fmt: skip
            continue
        note = f"Basel sets these zones at confidence {BASEL_CONFIDENCE}, not {confidence}"
        rows[name] = {
            **row,
            "cumulative_probability": light.cumulative_probability,
            "zone": light.zone,
            "amber_from": light.amber_from,
            "red_from": light.red_from,
            "note": "" if light.basel else note,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "period"
    return frame.astype({"amber_from": "Int64", "red_from": "Int64"})


def _es_tables(
    p: _Parameters, realised: pd.Series, laws: pd.Series
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return Z1 and Z2 on the backtest's forecasts, and the two p-values."""
    assert p.es_tests is not None
    test = es_backtest(realised, laws, confidence=p.confidence, draws=p.es_tests.draws,
                       rng=np.random.default_rng(p.es_tests.seed))  # fmt: skip
    note = "; ".join(test.notes)
    frame = pd.DataFrame(
        {
            "statistic": [test.z1, test.z2],
            "pvalue": [test.z1_pvalue, test.z2_pvalue],
            "forecasts": test.n,
            "exceedances": test.exceedances,
            "expected": test.expected,
            "draws": [test.draws - test.draws_without_exceedance, test.draws],
            # a note with a Z2 is about Z1 alone
            "note": [note, note if math.isnan(test.z2) else ""],
        },
        index=pd.Index(["z1", "z2"], name="test"),
    )
    return frame, {"es_z1_pvalue": test.z1_pvalue, "es_z2_pvalue": test.z2_pvalue}


def _es_caveat(p: _Parameters) -> str:
    """Return the ES tests' caveat, with the returns in a historical tail."""
    used = {
        "historical": p.window,
        "filtered_historical": p.window - p.filtered_warmup,
        "garch_filtered_historical": p.window,
    }.get(p.model)
    if used is None:
        return ES_CAVEAT
    count = f"{round(used * (1.0 - p.confidence), 10):g}"
    return f"{ES_CAVEAT} {ES_TAIL_CAVEAT.format(count=count)}"


def _evt_tables(p: _Parameters, portfolio: pd.Series) -> dict[str, pd.DataFrame]:
    """Return the EVT rows of the VaR and ES table, and the tables of the tail fit."""
    assert p.evt is not None
    rows, tails = {}, {}
    for method in EVT_MODELS:
        try:
            result = _evt_model(p, method)(portfolio)
        except (ValidationError, UndefinedMetricError) as exc:  # reported, as for Cornish-Fisher
            rows[method] = {"var": math.nan, "es": math.nan, "se_var": math.nan,
                            "se_es": math.nan, "note": str(exc)}  # fmt: skip
            continue
        rows[method] = {"var": result.var, "es": result.es, "se_var": result.se_var,
                        "se_es": result.se_es, "note": result.note}  # fmt: skip
        tail, fit = result.tail, result.tail.fit
        scale = 1.0 if result.next_volatility is None else result.next_volatility
        tails[method] = {
            "threshold": tail.threshold * scale,
            "observations": tail.n,
            "exceedances": tail.n_exceed,
            "xi": fit.xi,
            "se_xi": fit.se_xi,
            "beta": fit.beta * scale,
            "se_beta": fit.se_beta * scale,
            "hill_xi": math.nan if tail.hill_xi is None else tail.hill_xi,
            "next_volatility": math.nan if result.next_volatility is None else scale,
        }
    tail_frame = pd.DataFrame.from_dict(tails, orient="index")
    tail_frame.index.name = "method"
    settings = {"confidence": p.confidence, "min_exceedances": p.evt.min_exceedances}
    stability = evt_stability(portfolio, quantiles=EVT_QUANTILES, **settings)  # type: ignore[arg-type]
    excess = mean_excess(portfolio, quantiles=EVT_QUANTILES)
    return {
        "rows": pd.DataFrame.from_dict(rows, orient="index"),
        "evt_tail": tail_frame,
        "evt_stability": stability.set_index("threshold_quantile"),
        "evt_mean_excess": excess.set_index("threshold_quantile"),
    }


def _run(context: RunContext) -> ExperimentOutput:
    p: _Parameters = context.parameters  # type: ignore[assignment]
    aligned = None
    if p.returns_format is None:
        returns, aligned = _from_prices(context, p)
    else:
        returns = read_returns(context.inputs["returns"].read_bytes(), p.returns_format)
    require_periods_per_year(p.periods_per_year, returns.index)
    assets = [str(c) for c in returns.columns]
    w = weights(p.weights, assets)
    portfolio = (returns * w).sum(axis=1).rename("portfolio")
    cov = estimate_covariance(returns, p.covariance)
    common = {"confidence": p.confidence, "kind": ReturnKind.SIMPLE, "missing": NanPolicy.RAISE}
    vol = volatility_contributions(cov, w)
    hist = historical_es_contributions(returns, w, **common)  # type: ignore[arg-type]
    normal = normal_es_contributions(returns, w, **common)  # type: ignore[arg-type]
    contributions = pd.DataFrame(
        {
            "weight": w,
            "volatility": vol.component,
            "volatility_share": vol.share,
            "marginal_volatility": vol.marginal,
            "historical_es": hist.component,
            "historical_es_share": hist.share,
            "normal_es": normal.component,
            "normal_es_share": normal.share,
        }
    )
    contributions.index.name = "asset"
    try:
        cf = cornish_fisher(portfolio, confidence=p.confidence)
        cf_values, cf_note = (cf.var, cf.es), ""
    except UndefinedMetricError as exc:  # not a quantile for these moments: reported, not run
        cf_values, cf_note = (math.nan, math.nan), str(exc)
    fhs = filtered_historical(
        portfolio, confidence=p.confidence, decay=p.filtered_decay, warmup=p.filtered_warmup
    )
    var_es = pd.DataFrame(
        {
            "var": [
                historical_var(portfolio, confidence=p.confidence),
                parametric_var(portfolio, confidence=p.confidence),
                cf_values[0],
                fhs.var,
            ],
            "es": [
                historical_es(portfolio, confidence=p.confidence),
                parametric_es(portfolio, confidence=p.confidence),
                cf_values[1],
                fhs.es,
            ],
            "note": ["", "", cf_note, ""],
        },
        index=pd.Index(
            ["historical", "normal", "cornish_fisher", "filtered_historical"], name="method"
        ),
    )
    extra: dict[str, Tagged] = {}
    rows = []
    for wanted, build in ((p.evt, _evt_tables), (p.garch, _garch_tables)):
        if wanted is not None:
            found = build(p, portfolio)
            rows.append(found.pop("rows"))
            extra |= {name: Tagged(frame, "descriptive") for name, frame in found.items()}
    dcc_volatility = None
    if p.garch is not None and p.garch.dcc:
        dcc, dcc_volatility = _dcc_tables(p, returns, w)
        per_asset = dcc.pop("assets")
        portfolio_fit = extra["garch_fit"].value
        assert isinstance(portfolio_fit, pd.DataFrame)
        if not per_asset.empty:  # each asset's GARCH row under the portfolio's
            joined = pd.concat([portfolio_fit, per_asset])
            joined.index.name = "series"
            extra["garch_fit"] = Tagged(joined, "descriptive")
        extra |= {name: Tagged(frame, "descriptive") for name, frame in dcc.items()}
    copula_headline: dict[str, float] = {}
    if p.copula is not None:
        copula, copula_headline = _copula_tables(p, returns)
        extra |= {name: Tagged(frame, "descriptive") for name, frame in copula.items()}
    if p.regimes is not None:
        regime, regime_headline = _regime_tables(p, returns, w, portfolio)
        extra |= {name: Tagged(frame, "descriptive") for name, frame in regime.items()}
        copula_headline |= regime_headline
    if rows:
        var_es = pd.concat([var_es, *rows])[["var", "es", "se_var", "se_es", "note"]]
        var_es.index.name = "method"
        var_es["note"] = var_es["note"].fillna("")
    laws = _forecasts(p, portfolio)
    realised = portfolio.loc[laws.index]
    forecasts = pd.Series([law.var for law in laws], index=laws.index, name="var")
    test = var_backtest(realised, forecasts, confidence=p.confidence)
    hits = realised < -forecasts
    path = pd.DataFrame({"return": realised, "var": forecasts, "exceedance": hits})
    tests = {"traffic_light": _zones(hits, p.confidence)}
    es_pvalues: dict[str, float] = {}
    if p.es_tests is not None:
        path.insert(2, "es", [law.es for law in laws])
        tests["es_backtest"], es_pvalues = _es_tables(p, realised, laws)
    scalars = {
        "volatility_annual": Tagged(vol.total * math.sqrt(p.periods_per_year), "descriptive"),
        "effective_number_of_bets": Tagged(effective_number_of_bets(cov, w), "descriptive"),
        "backtest_exceedances": Tagged(float(test.exceedances), "out_of_sample"),
        "backtest_expected": Tagged(test.expected, "out_of_sample"),
        "kupiec_pvalue": Tagged(test.kupiec_pvalue, "out_of_sample"),
        "independence_pvalue": Tagged(test.independence_pvalue, "out_of_sample"),
        "conditional_coverage_pvalue": Tagged(test.conditional_coverage_pvalue, "out_of_sample"),
        **{name: Tagged(value, "out_of_sample") for name, value in es_pvalues.items()},
    }
    garch_fit = extra["garch_fit"].value if "garch_fit" in extra else None
    if isinstance(garch_fit, pd.DataFrame) and not garch_fit.empty:
        next_vol = float(garch_fit["next_volatility"].iloc[0])
        scalars["garch_next_volatility_annual"] = Tagged(
            next_vol * math.sqrt(p.periods_per_year), "descriptive"
        )
    if dcc_volatility is not None:
        scalars["dcc_next_volatility_annual"] = Tagged(dcc_volatility, "descriptive")
    scalars |= {name: Tagged(value, "descriptive") for name, value in copula_headline.items()}
    caveats = " ".join(
        text
        for text, used in (
            (CAVEATS, True),
            (ZONES_CAVEAT, True),
            (_es_caveat(p), p.es_tests is not None),
            (EVT_CAVEAT, p.evt is not None),
            (GARCH_CAVEAT, p.garch is not None),
            (DCC_CAVEAT, p.garch is not None and p.garch.dcc),
            (COPULA_CAVEAT, p.copula is not None),
            (COPULA_RETURNS_CAVEAT, p.copula is not None and p.copula.margins == "returns"),
            (REGIMES_CAVEAT, p.regimes is not None),
        )
        if used
    )
    if aligned is not None:
        caveats = " ".join((_prices_notice(p, aligned), b.OWN_NOTICE, caveats))
        extra["coverage"] = Tagged(aligned.coverage, "descriptive")
        scalars["common_days"] = Tagged(float(aligned.common_days), "descriptive")
    return ExperimentOutput(
        tables={
            "covariance": Tagged(cov.matrix, "descriptive"),
            "contributions": Tagged(contributions, "descriptive"),
            "var_es": Tagged(var_es, "descriptive"),
            "var_backtest": Tagged(path, "out_of_sample"),
            **{name: Tagged(frame, "out_of_sample") for name, frame in tests.items()},
            **extra,
        },
        scalars=scalars,
        notice=returns_notice(caveats, p.returns_price_type),
    )


SCHEMA = KindSchema(
    inputs=(
        f.file(
            "returns",
            "CSV of simple returns, one column per asset, read with returns_format; or give "
            "own series instead.",
            "CSV di rendimenti semplici, una colonna per attivo, letto con returns_format; "
            "oppure dai le tue serie.",
            required=False,
        ),
        f.file(
            "ecb_fx",
            "The ECB's reference rates (eurofxref-hist.zip), when an own series is in another "
            "currency.",
            "I cambi di riferimento della BCE (eurofxref-hist.zip), quando una tua serie è in "
            "un'altra valuta.",
            required=False,
        ),
        *b.input_specs()[-2:],
    ),
    parameters=(
        replace(f.RETURNS_FORMAT, required=False),
        replace(f.RETURNS_PRICE_TYPE, required=False),
        b.OWN_SERIES_FIELD,
        f.table(
            "prices",
            "With own series: how their price files become returns.",
            "Con le tue serie: come i loro file di prezzi diventano rendimenti.",
            (
                f.choice(
                    "frequency",
                    "daily, weekly (the last common day of each week) or monthly.",
                    "giornaliera, settimanale (l'ultimo giorno comune di ogni settimana) o "
                    "mensile.",
                    FREQUENCIES,
                ),
                f.text(
                    "currency",
                    "The returns' currency, an ECB code such as EUR, or native when every file "
                    "shares one.",
                    "La valuta dei rendimenti, un codice BCE come EUR, oppure native se tutti i "
                    "file ne hanno una sola.",
                ),
                f.choice(
                    "repeated_prices",
                    "keep or drop a day whose price equals the previous one (a file repeating "
                    "the last NAV on a closed day).",
                    "tenere o togliere un giorno con il prezzo uguale al precedente (un file che "
                    "ripete l'ultimo NAV in un giorno di chiusura).",
                    REPEATED,
                ),
            ),
            required=False,
        ),
        f.mapping(
            "weights",
            "Fixed weight of each asset, by asset name; every column of the file is listed.",
            "Peso fisso di ogni attivo, per nome; ogni colonna del file è elencata.",
            FieldKind.TEXT,
            f.number("weight", "Weight of the asset.", "Peso dell'attivo.", unit="fraction"),
        ),
        f.COVARIANCE,
        f.number(
            "confidence",
            "Confidence level of VaR and ES, e.g. 0.99.",
            "Livello di confidenza di VaR ed ES, ad esempio 0,99.",
            minimum=0.5,
            maximum=1.0,
            open_minimum=True,
            open_maximum=True,
            unit="fraction",
        ),
        f.PERIODS_PER_YEAR,
        f.table(
            "filtered",
            "The EWMA filter of filtered historical simulation.",
            "Il filtro EWMA della simulazione storica filtrata.",
            (
                f.number(
                    "decay",
                    "Weight of each older squared return, between 0 and 1 (e.g. 0.94).",
                    "Peso di ogni rendimento al quadrato più vecchio, tra 0 e 1 (ad esempio 0,94).",
                ),
                f.integer(
                    "warmup",
                    "Periods used to start the variance filter.",
                    "Periodi usati per avviare il filtro della varianza.",
                    minimum=1,
                    unit="periods",
                ),
            ),
        ),
        f.table(
            "backtest",
            "The VaR backtest: one-step forecasts from a rolling window.",
            "Il backtest del VaR: previsioni a un passo da una finestra mobile.",
            (
                f.integer(
                    "window",
                    "Returns before each date used for its forecast.",
                    "Rendimenti precedenti a ogni data usati per la sua previsione.",
                    minimum=2,
                    unit="periods",
                ),
                f.choice(
                    "model",
                    "The VaR model of the forecasts; evt and evt_filtered need the evt table, "
                    "the garch models the garch table.",
                    "Il modello di VaR delle previsioni; evt ed evt_filtered richiedono la "
                    "tabella evt, i modelli garch la tabella garch.",
                    BACKTEST_MODELS + EVT_MODELS + GARCH_MODELS,
                ),
                f.table(
                    "expected_shortfall",
                    "Also test the expected shortfall of the same forecasts, with Acerbi and "
                    "Székely's Z1 and Z2 (optional).",
                    "Verifica anche l'expected shortfall delle stesse previsioni, con Z1 e Z2 "
                    "di Acerbi e Székely (facoltativa).",
                    (
                        f.integer(
                            "draws",
                            "Simulated histories behind each p-value (at least 999, e.g. 10000).",
                            "Storie simulate dietro ogni p-value (almeno 999, ad esempio 10000).",
                            minimum=MIN_DRAWS,
                        ),
                        f.integer(
                            "seed",
                            "The seed of the draws: the same seed gives the same p-values.",
                            "Il seme delle estrazioni: lo stesso seme dà gli stessi p-value.",
                            minimum=0,
                        ),
                    ),
                    required=False,
                ),
            ),
        ),
        f.table(
            "evt",
            "Extreme value theory: a generalised Pareto tail above a high threshold (optional).",
            "Teoria dei valori estremi: una coda di Pareto generalizzata sopra una soglia alta "
            "(facoltativa).",
            (
                f.number(
                    "threshold_quantile",
                    "Quantile of the losses used as the threshold, between 0.80 and 0.99.",
                    "Quantile delle perdite usato come soglia, tra 0,80 e 0,99.",
                    minimum=THRESHOLD_QUANTILES[0],
                    maximum=THRESHOLD_QUANTILES[1],
                    unit="fraction",
                ),
                f.integer(
                    "min_exceedances",
                    "The fewest losses above the threshold a fit accepts (at least 25).",
                    "Il minimo di perdite sopra la soglia che una stima accetta (almeno 25).",
                    minimum=MIN_EXCEEDANCES,
                ),
            ),
            required=False,
        ),
        f.table(
            "garch",
            "GARCH volatility: a GARCH or GJR-GARCH fit by maximum likelihood (optional).",
            "Volatilità GARCH: una stima GARCH o GJR-GARCH di massima verosimiglianza "
            "(facoltativa).",
            (
                f.choice(
                    "model",
                    "garch, or gjr (losses raise volatility more than gains of the same size).",
                    "garch, o gjr (le perdite alzano la volatilità più dei guadagni uguali).",
                    MODELS,
                ),
                f.choice(
                    "distribution",
                    "The innovations: normal or Student-t.",
                    "Le innovazioni: normale o t di Student.",
                    DISTRIBUTIONS,
                ),
                f.choice(
                    "mean",
                    "An estimated constant mean, or zero.",
                    "Una media costante stimata, oppure zero.",
                    MEANS,
                ),
                f.integer(
                    "diagnostic_lags",
                    "Lags of the Ljung-Box and ARCH-LM tests.",
                    "Ritardi dei test di Ljung-Box e ARCH-LM.",
                    minimum=1,
                    unit="periods",
                ),
                f.integer(
                    "refit_every",
                    "In the backtest, re-estimate the parameters every this many forecasts.",
                    "Nel backtest, stima di nuovo i parametri ogni questo numero di previsioni.",
                    minimum=1,
                    unit="periods",
                ),
                f.boolean(
                    "dcc",
                    "Also fit DCC correlations between the assets (at least two).",
                    "Stima anche le correlazioni DCC tra gli attivi (almeno due).",
                ),
            ),
            required=False,
        ),
        f.table(
            "copula",
            "Copulas: how the assets fall together, fitted to their ranks (optional).",
            "Copule: come gli attivi cadono insieme, stimate sui loro ranghi (facoltativa).",
            (
                f.listing(
                    "families",
                    "The families to fit: gaussian; t (joint tails fatter than the normal's); "
                    "clayton (lower tail only, for positively dependent assets only).",
                    "Le famiglie da stimare: gaussian; t (code congiunte più grasse della "
                    "normale); clayton (solo la coda bassa, solo per attivi che si muovono "
                    "insieme).",
                    f.choice(
                        "family", "A copula family.", "Una famiglia di copule.", COPULA_FAMILIES
                    ),
                ),
                f.choice(
                    "margins",
                    "What is ranked: garch, each asset's GARCH residuals (recommended for daily "
                    "data; needs the garch table), or returns, the raw returns, whose "
                    "clustered volatility imitates tail dependence.",
                    "Che cosa si ordina: garch, i residui GARCH di ogni attivo (consigliato per "
                    "dati giornalieri; richiede la tabella garch), oppure returns, i rendimenti "
                    "grezzi, la cui volatilità a grappoli imita la dipendenza nelle code.",
                    COPULA_MARGINS,
                ),
                f.number(
                    "tail_quantile",
                    "The level q of the joint-crash check: the chance that both are in their "
                    "worst q, e.g. 0.05 (at most 0.25).",
                    "Il livello q del controllo dei crolli congiunti: la probabilità che "
                    "entrambi siano nel loro peggior q, ad esempio 0,05 (al massimo 0,25).",
                    minimum=0.0,
                    maximum=COPULA_MAX_QUANTILE,
                    open_minimum=True,
                    unit="fraction",
                ),
            ),
            required=False,
        ),
        f.table(
            "regimes",
            "Regimes: calm and turbulent stretches, a Markov-switching model (optional).",
            "Regimi: tratti calmi e turbolenti, un modello a cambio di regime di Markov "
            "(facoltativa).",
            (
                f.integer(
                    "regimes",
                    "The number of regimes: 2 or 3.",
                    "Il numero di regimi: 2 o 3.",
                    minimum=2,
                    maximum=3,
                ),
                f.integer(
                    "starts",
                    "Random starts of the fit, on top of its two fixed ones (e.g. 10).",
                    "Partenze casuali della stima, oltre alle sue due fisse (ad esempio 10).",
                    minimum=0,
                ),
                f.choice(
                    "series",
                    "What switches: portfolio, its return alone; or assets, every asset's "
                    "jointly (more parameters, and fat-tailed days can pass for a regime).",
                    "Che cosa cambia regime: portfolio, il solo rendimento del portafoglio; "
                    "oppure assets, quelli di tutti gli attivi insieme (più parametri, e i "
                    "giorni dalle code grasse possono sembrare un regime).",
                    REGIME_SERIES,
                ),
                f.integer(
                    "seed",
                    "The seed of the random starts: the same seed gives the same fit.",
                    "Il seme delle partenze casuali: lo stesso seme dà la stessa stima.",
                    minimum=0,
                ),
            ),
            required=False,
        ),
    ),
)
"""What ``risk_report`` accepts (design note 12.1)."""

KIND = ExperimentKind(
    name="risk_report",
    description="Portfolio risk: covariance, contributions, VaR/ES and a VaR backtest",
    inputs=(),
    needs_seed=False,
    parameters=_PARAMETERS,
    optional_parameters=_OPTIONAL,
    parse=_parse,
    run=_run,
    optional_inputs=("returns", "ecb_fx"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
