"""Experiment kind ``fama_macbeth``: Fama-MacBeth regressions on Ken French portfolios (13.2b).

The two passes of :func:`qrlab.stats.fama_macbeth` on monthly US test portfolios and factors
from the Kenneth R. French Data Library (``docs/design/13.2-fama-macbeth.md``, step 13.2b).

Inputs, each a Ken French zip as downloaded (or from the raw store, whose provenance sidecar
is read and whose SHA-256 is checked):

- ``portfolios``: the test assets, ``25_Portfolios_5x5`` or ``10_Industry_Portfolios``;
- ``factors``: ``F-F_Research_Data_Factors`` for ``capm``, ``ff3`` and ``ff3_mom``, or
  ``F-F_Research_Data_5_Factors_2x3`` for ``ff5`` and ``ff5_mom``; its ``RF`` column is the
  risk-free rate;
- ``momentum``: ``F-F_Momentum_Factor``, only with ``ff3_mom`` and ``ff5_mom``.

Each portfolio's excess return is its return less RF in the same month. The factors are used
as published: ``Mkt-RF`` is already an excess return, the others are long-short returns. The
window must lie inside every file, with no missing value in it: nothing is trimmed or filled.

Outputs, all ``in_sample`` (full-sample betas and premia, nothing held out), per month and not
annualised:

- ``premia``: per coefficient, the premium with its Fama-MacBeth and Shanken errors, and the
  factor's mean;
- ``assets``: per test portfolio, the mean excess return, the fitted one, the pricing error
  and the first-pass betas;
- ``per_period``: the cross-sectional coefficients of every month;
- ``cumulative``: their running sums; the slope of each line is the premium;
- ``joint_tests`` (design note 19.2): the joint tests that every pricing error is zero, GRS on
  the time-series intercepts and the Fama-MacBeth χ² on the cross-sectional errors, with
  Fama-MacBeth's covariance (the stated lags) and with Shanken's. A test that cannot be computed
  (T <= N + K for GRS, or a singular covariance) is a row of NaN with its reason; the run goes
  on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ken_french import (
    EQUAL_WEIGHTED_MONTHLY,
    VALUE_WEIGHTED_MONTHLY,
    parse_ken_french,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, whole
from qrlab.experiments.kinds._studies import HAC_LAGS, describe, ken_french_provenance
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema
from qrlab.stats import GRSResult, PricingErrorTests, fama_macbeth, grs_test, pricing_error_tests
from qrlab.stats.factors import MOMENTUM, FactorSet

__all__ = ["FACTOR_FILES", "KIND", "MODELS", "MOMENTUM_FILE", "SCHEMA", "TEST_ASSETS", "WEIGHTING"]

_NAME = "fama_macbeth"

TEST_ASSETS: Mapping[str, str] = {
    "size_bm_25": "25_Portfolios_5x5",
    "industries_10": "10_Industry_Portfolios",
}
"""``test_assets`` -> the Ken French portfolio file."""

WEIGHTING: Mapping[str, str] = {"value": VALUE_WEIGHTED_MONTHLY, "equal": EQUAL_WEIGHTED_MONTHLY}
"""``weighting`` -> the portfolio file's monthly return section."""

MODELS: Mapping[str, FactorSet] = {
    "capm": FactorSet.CAPM,
    "ff3": FactorSet.FF3,
    "ff5": FactorSet.FF5,
    "ff3_mom": FactorSet.FF3_MOM,
    "ff5_mom": FactorSet.FF5_MOM,
}
"""``model`` -> its factors."""

FACTOR_FILES: Mapping[str, str] = {
    "capm": "F-F_Research_Data_Factors",
    "ff3": "F-F_Research_Data_Factors",
    "ff3_mom": "F-F_Research_Data_Factors",
    "ff5": "F-F_Research_Data_5_Factors_2x3",
    "ff5_mom": "F-F_Research_Data_5_Factors_2x3",
}
"""``model`` -> the factor file that has its factors and RF."""

MOMENTUM_FILE = "F-F_Momentum_Factor"
_MOMENTUM_COLUMN = "Mom"  # the US file's name for momentum
_RF = "RF"
_TAG = "in_sample"
_PARAMETERS = ("test_assets", "weighting", "model", "start", "end", "intercept", "hac_lags")
_NOTICE = (
    "Fama-MacBeth regressions with full-sample betas: every number is in sample. Premia, "
    "errors and pricing errors are per month, in decimals, not annualised. The Fama-MacBeth "
    "errors ignore that the betas are estimated; Shanken's correction allows for it but assumes "
    "errors that are iid over time. Estimated betas also pull the premia towards zero, and no "
    "error corrects that. A factor whose betas barely differ across portfolios can look priced "
    "by accident, and a few portfolios lined up on one characteristic flatter the "
    "cross-sectional R-squared: see the methodology page on errors in variables in "
    "cross-sectional tests. The Ken French portfolios and factors are US research data, "
    "revised between vintages."
)
_JOINT_NOTICE = (
    "Joint tests of the pricing errors: GRS tests that every time-series intercept is zero on an "
    "F distribution that is exact only for normal errors independent over time; the "
    "Fama-MacBeth chi-squared tests the cross-sectional errors, with Fama-MacBeth's covariance "
    "and with Shanken's. A rejection says the errors are not all zero, not that they are large: "
    "the Sharpe ratios and the mean absolute error give their size. P-values of several models "
    "on the same portfolios are several tests, not corrected for multiple testing."
)
_GRS = "time-series intercepts; normal errors independent over time; traded factors"


@dataclass(frozen=True)
class _Parameters:
    test_assets: str
    weighting: str
    model: str
    first: pd.Timestamp  # month ends
    last: pd.Timestamp
    intercept: bool
    hac_lags: int


def _month_end(value: date) -> pd.Timestamp:
    return pd.Timestamp(value) + pd.offsets.MonthEnd(0)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(parameters, required=set(_PARAMETERS), optional=set(), where="[parameters]")
    test_assets = choice(parameters, "test_assets", set(TEST_ASSETS))
    weighting = choice(parameters, "weighting", set(WEIGHTING))
    model = choice(parameters, "model", set(MODELS))
    first = _month_end(day(parameters, "start"))
    last = _month_end(day(parameters, "end"))
    if first >= last:
        raise ValidationError("start's month must come before end's month")
    return _Parameters(
        test_assets=test_assets,
        weighting=weighting,
        model=model,
        first=first,
        last=last,
        intercept=boolean(parameters, "intercept"),
        hac_lags=whole(parameters, "hac_lags", minimum=0),
    )


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    uses = MODELS[parameters.model].uses_momentum
    if uses and "momentum" not in given:
        raise ValidationError(
            f"model {parameters.model} needs the momentum input ({MOMENTUM_FILE})"
        )
    if not uses and "momentum" in given:
        raise ValidationError(
            f"model {parameters.model} has no momentum factor: remove the momentum input"
        )


def _window(
    frame: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp, what: str
) -> pd.DataFrame:
    """Return the months from ``first`` to ``last``; a gap or a missing value is refused."""
    span = f"{first:%Y-%m} to {last:%Y-%m}"
    if frame.index[0] > first or frame.index[-1] < last:
        raise ValidationError(
            f"{what} covers {frame.index[0]:%Y-%m} to {frame.index[-1]:%Y-%m}, which does not "
            f"include the window {span}"
        )
    window = frame.loc[first:last]
    if not window.index.equals(pd.date_range(first, last, freq="ME")):
        raise ValidationError(f"{what} does not have every month from {span}")
    missing = window.isna().to_numpy()
    if missing.any():
        row, column = (int(i[0]) for i in np.nonzero(missing))
        raise ValidationError(
            f"{what}: column {window.columns[column]!r} is missing in "
            f"{window.index[row]:%Y-%m}; the test needs a balanced panel"
        )
    return window


def _excess(returns: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Return each portfolio's return less the risk-free rate of the same month."""
    return returns.sub(rf, axis=0)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    facts: list[str] = []

    def read(name: str, dataset: str, section: str | None = None) -> pd.DataFrame:
        path = context.inputs[name]
        provenance = ken_french_provenance(path, dataset)
        facts.append(describe(provenance))
        data = parse_ken_french(
            path.read_bytes(), provenance, frequency=Frequency.MONTHLY, section=section
        ).data
        return _window(data, p.first, p.last, dataset)

    portfolios = read("portfolios", TEST_ASSETS[p.test_assets], WEIGHTING[p.weighting])
    published = read("factors", FACTOR_FILES[p.model])
    columns = [_MOMENTUM_COLUMN if c == MOMENTUM else c for c in MODELS[p.model].value]
    if MODELS[p.model].uses_momentum:
        published = pd.concat([published, read("momentum", MOMENTUM_FILE)], axis=1)
    factors = published[columns]
    excess = _excess(portfolios, published[_RF])
    result = fama_macbeth(excess, factors, intercept=p.intercept, hac_lags=p.hac_lags)
    section = result.cross_section

    premia = result.table.rename_axis("coefficient")
    means = excess.mean()
    assets = pd.DataFrame(
        {
            "mean_excess_return": means,
            "fitted": means - section.pricing_errors,
            "pricing_error": section.pricing_errors,
        }
    )
    assets = pd.concat([assets, result.betas.add_prefix("beta_")], axis=1).rename_axis("asset")
    per_period = section.gammas.rename_axis("date")
    cumulative = per_period.cumsum()
    errors = section.pricing_errors.to_numpy()
    alphas = means - result.betas.to_numpy() @ factors.mean().to_numpy()  # OLS intercepts
    joint, grs = _joint_tests(excess, factors, p)
    assets.insert(3, "time_series_alpha", alphas)
    assets.insert(4, "alpha_tvalue", math.nan if grs is None else grs.alpha_tvalues)
    tables = {
        "premia": Tagged(premia, _TAG),
        "assets": Tagged(assets, _TAG),
        "per_period": Tagged(per_period, _TAG),
        "cumulative": Tagged(cumulative, _TAG),
        "joint_tests": Tagged(joint, _TAG),
    }
    scalars = {
        "cross_sectional_r_squared": Tagged(section.r_squared, _TAG),
        "mean_absolute_pricing_error": Tagged(float(np.mean(np.abs(errors))), _TAG),
        "shanken_c": Tagged(result.shanken_c, _TAG),
        "months": Tagged(float(section.n_periods), _TAG),
        "test_portfolios": Tagged(float(section.n_assets), _TAG),
        "grs": Tagged(_cell(joint, "grs", "statistic"), _TAG),
        "grs_pvalue": Tagged(_cell(joint, "grs", "pvalue"), _TAG),
        "fm_chi2_pvalue": Tagged(_cell(joint, "fm_chi2", "pvalue"), _TAG),
        "fm_chi2_shanken_pvalue": Tagged(_cell(joint, "fm_chi2_shanken", "pvalue"), _TAG),
    }
    notice = " ".join([_NOTICE, _JOINT_NOTICE, *(f"Data: {fact}." for fact in facts), ADVICE])
    return ExperimentOutput(tables=tables, scalars=scalars, notice=notice)


def _cell(table: pd.DataFrame, row: str, column: str) -> float:
    return float(table[column].to_dict()[row])


def _joint_tests(
    excess: pd.DataFrame, factors: pd.DataFrame, p: _Parameters
) -> tuple[pd.DataFrame, GRSResult | None]:
    """Return the table of the joint tests, and GRS's result when it could be computed."""
    nan = math.nan
    grs: GRSResult | None
    try:
        grs = grs_test(excess, factors)
        grs_row = [grs.statistic, f"F({grs.df_num}, {grs.df_den})", grs.df_num, grs.df_den,
                   grs.pvalue, grs.sharpe_factors, grs.sharpe_all, _GRS]  # fmt: skip
    except ValidationError as exc:
        grs = None
        grs_row = [nan, "F", nan, nan, nan, nan, nan, f"not computed: {exc}"]
    lags = f"Fama-MacBeth's covariance with {p.hac_lags} Newey-West lags; betas taken as known"
    shanken = "Shanken's covariance, for estimated betas; errors iid over time"
    tests: PricingErrorTests | None
    try:
        tests = pricing_error_tests(excess, factors, intercept=p.intercept, hac_lags=p.hac_lags)
    except ValidationError as exc:
        tests, lags, shanken = None, f"not computed: {exc}", f"not computed: {exc}"
    rows = [grs_row]
    for which, assumption in (("fm", lags), ("shanken", shanken)):
        if tests is None:
            rows.append([nan, "chi2", nan, nan, nan, nan, nan, assumption])
            continue
        statistic = tests.chi2 if which == "fm" else tests.chi2_shanken
        pvalue = tests.pvalue if which == "fm" else tests.pvalue_shanken
        rows.append([statistic, f"chi2({tests.df})", tests.df, nan, pvalue, nan, nan, assumption])
    table = pd.DataFrame(
        rows,
        index=pd.Index(["grs", "fm_chi2", "fm_chi2_shanken"], name="test"),
        columns=["statistic", "distribution", "df_num", "df_den", "pvalue", "sharpe_factors",
                 "sharpe_all", "assumption"],
    )  # fmt: skip
    for column in ("statistic", "df_num", "df_den", "pvalue", "sharpe_factors", "sharpe_all"):
        table[column] = table[column].astype(float)
    return table, grs


SCHEMA = KindSchema(
    inputs=(
        s.file(
            "portfolios",
            "Ken French test portfolios, monthly (25 size and book-to-market, or 10 industries), "
            "the zip file as downloaded.",
            "Portafogli di prova Ken French, mensili (25 per dimensione e book-to-market, o 10 "
            "settoriali), il file zip così come scaricato.",
        ),
        s.file(
            "factors",
            "Ken French factor file, monthly: three factors for capm, ff3 and ff3_mom, five "
            "factors for ff5 and ff5_mom; the zip as downloaded.",
            "File dei fattori Ken French, mensile: tre fattori per capm, ff3 e ff3_mom, cinque "
            "fattori per ff5 e ff5_mom; lo zip così come scaricato.",
        ),
        s.file(
            "momentum",
            "Ken French momentum factor, monthly; only with ff3_mom and ff5_mom.",
            "Fattore momentum Ken French, mensile; solo con ff3_mom e ff5_mom.",
            required=False,
        ),
    ),
    parameters=(
        s.choice(
            "test_assets",
            "The test portfolios: size_bm_25 or industries_10.",
            "I portafogli di prova: size_bm_25 o industries_10.",
            tuple(TEST_ASSETS),
        ),
        s.choice(
            "weighting",
            "The portfolios' value-weighted or equal-weighted returns.",
            "I rendimenti dei portafogli pesati per capitalizzazione o in parti uguali.",
            tuple(WEIGHTING),
        ),
        s.choice(
            "model",
            "The factors: capm, ff3, ff5, ff3_mom or ff5_mom.",
            "I fattori: capm, ff3, ff5, ff3_mom o ff5_mom.",
            tuple(MODELS),
        ),
        s.day(
            "start",
            "First month of the sample (any day of it).",
            "Primo mese del campione (un giorno qualsiasi).",
        ),
        s.day(
            "end",
            "Last month of the sample (any day of it), after start's month.",
            "Ultimo mese del campione (un giorno qualsiasi), dopo il mese di inizio.",
        ),
        s.boolean(
            "intercept",
            "Whether the cross-sectional regressions have a zero-beta rate (an intercept).",
            "Se le regressioni cross-section hanno un tasso a beta zero (un'intercetta).",
        ),
        HAC_LAGS,
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Fama-MacBeth regressions on Ken French portfolios: factor premia with Fama-MacBeth "
        "and Shanken errors, pricing errors, in sample"
    ),
    inputs=("portfolios", "factors"),
    needs_seed=False,
    parameters=_PARAMETERS,
    parse=_parse,
    run=_run,
    optional_inputs=("momentum",),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
