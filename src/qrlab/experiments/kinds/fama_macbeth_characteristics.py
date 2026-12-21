"""Kind ``fama_macbeth_characteristics``: Fama-MacBeth on lagged characteristics (19.3b).

The cross-sections of :func:`qrlab.stats.characteristic_premia` on monthly US test portfolios
from the Kenneth R. French Data Library (``docs/design/19.3-fama-macbeth-unbalanced.md``): one
regression a month on the portfolios that have a return that month and every characteristic
``lag`` months before. Portfolios enter and leave: the 49 industries have no firms in some
early years, and those months are absent, not filled.

Inputs, each a Ken French zip as downloaded (or from the raw store, whose provenance sidecar is
read and whose SHA-256 is checked):

- ``portfolios``: ``49_Industry_Portfolios``, ``10_Industry_Portfolios`` or
  ``25_Portfolios_5x5``, with their monthly returns and the size of their firms;
- ``factors``: ``F-F_Research_Data_Factors``, for its risk-free rate ``RF`` only.

Each portfolio's excess return is its return less RF in the same month. The characteristic
``log_size`` is the natural log of the file's average firm size (``Average Firm Size``, or
``Average Market Cap`` in the 25 size/book-to-market file), in millions of USD. Every month
from ``lag`` months before ``start`` to ``end`` must be in the portfolio file, and RF must have
every month from ``start`` to ``end``.

Outputs, all ``in_sample``, per month and not annualised:

- ``premia``: per coefficient, the premium with its Fama-MacBeth error, t and p;
- ``per_period``: each month's coefficients, its number of portfolios and its R-squared;
- ``cumulative``: the running sums of the coefficients; the slope of each line is the premium;
- ``assets``: per portfolio, the mean excess return and the pricing error over the months it is
  in, their number, and its mean characteristic;
- ``skipped``: the months left out, with the reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ken_french import (
    AVERAGE_FIRM_SIZE,
    AVERAGE_MARKET_CAP,
    EQUAL_WEIGHTED_MONTHLY,
    VALUE_WEIGHTED_MONTHLY,
    parse_ken_french,
    parse_ken_french_table,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, whole
from qrlab.experiments.kinds._studies import HAC_LAGS, describe, ken_french_provenance
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema
from qrlab.stats import characteristic_premia

__all__ = ["CHARACTERISTICS", "FACTOR_FILE", "KIND", "SCHEMA", "TEST_ASSETS", "WEIGHTING"]

_NAME = "fama_macbeth_characteristics"

TEST_ASSETS: Mapping[str, tuple[str, str]] = {
    "industries_49": ("49_Industry_Portfolios", AVERAGE_FIRM_SIZE),
    "industries_10": ("10_Industry_Portfolios", AVERAGE_FIRM_SIZE),
    "size_bm_25": ("25_Portfolios_5x5", AVERAGE_MARKET_CAP),
}
"""``test_assets`` -> the Ken French portfolio file and its section with the firms' size."""

WEIGHTING: Mapping[str, str] = {"value": VALUE_WEIGHTED_MONTHLY, "equal": EQUAL_WEIGHTED_MONTHLY}
"""``weighting`` -> the portfolio file's monthly return section."""

CHARACTERISTICS = ("log_size",)
"""The characteristics a run may use (design note 19.3: book-to-market waits for its timing)."""

FACTOR_FILE = "F-F_Research_Data_Factors"
_RF = "RF"
_TAG = "in_sample"
_PARAMETERS = (
    "test_assets",
    "weighting",
    "characteristics",
    "lag",
    "min_assets",
    "start",
    "end",
    "intercept",
    "hac_lags",
)
_NOTICE = (
    "Fama-MacBeth regressions on characteristics, one cross-section a month on the portfolios "
    "present that month: every number is in sample, per month, in decimals, not annualised. "
    "Each return is regressed on the characteristics {lag} month(s) before it. The file's firm "
    "size for a month may already be measured at the end of the month before, so the stated "
    "lag is the least delay, never less. A characteristic is observed, not estimated, so there "
    "is no Shanken correction. Each month's regression is ordinary least squares, so a small "
    "portfolio counts as much as a large one. Firm size moves with the portfolio's own past "
    "returns, so its premium mixes size with reversal: the result is descriptive. Months with "
    "fewer than {min_assets} portfolios, or with characteristics that do not vary, are left out "
    "and listed. The portfolio sets are fixed after the fact, from CRSP; the Ken French data "
    "are US research data, revised between vintages."
)


@dataclass(frozen=True)
class _Parameters:
    test_assets: str
    weighting: str
    characteristics: tuple[str, ...]
    lag: int
    min_assets: int
    first: pd.Timestamp  # month ends
    last: pd.Timestamp
    intercept: bool
    hac_lags: int


def _month_end(value: date) -> pd.Timestamp:
    return pd.Timestamp(value) + pd.offsets.MonthEnd(0)


def _characteristics(parameters: Mapping[str, object]) -> tuple[str, ...]:
    raw = parameters["characteristics"]
    if not isinstance(raw, list) or not raw or not all(isinstance(n, str) for n in raw):
        raise ValidationError("characteristics must be a non-empty list of names")
    if len(set(raw)) != len(raw):
        raise ValidationError("characteristics: a characteristic is listed twice")
    if unknown := [n for n in raw if n not in CHARACTERISTICS]:
        raise ValidationError(
            f"characteristics must be among {list(CHARACTERISTICS)}, got {unknown}"
        )
    return tuple(raw)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(parameters, required=set(_PARAMETERS), optional=set(), where="[parameters]")
    test_assets = choice(parameters, "test_assets", set(TEST_ASSETS))
    weighting = choice(parameters, "weighting", set(WEIGHTING))
    characteristics = _characteristics(parameters)
    first = _month_end(day(parameters, "start"))
    last = _month_end(day(parameters, "end"))
    if first >= last:
        raise ValidationError("start's month must come before end's month")
    return _Parameters(
        test_assets=test_assets,
        weighting=weighting,
        characteristics=characteristics,
        lag=whole(parameters, "lag", minimum=1),
        min_assets=whole(parameters, "min_assets", minimum=1),
        first=first,
        last=last,
        intercept=boolean(parameters, "intercept"),
        hac_lags=whole(parameters, "hac_lags", minimum=0),
    )


def _months(
    frame: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp, what: str
) -> pd.DataFrame:
    """Return the months from ``first`` to ``last``, every one present; NaN values are kept."""
    span = f"{first:%Y-%m} to {last:%Y-%m}"
    if frame.index[0] > first or frame.index[-1] < last:
        raise ValidationError(
            f"{what} covers {frame.index[0]:%Y-%m} to {frame.index[-1]:%Y-%m}, which does not "
            f"include {span}"
        )
    window = frame.loc[first:last]
    if not window.index.equals(pd.date_range(first, last, freq="ME")):
        raise ValidationError(f"{what} does not have every month from {span}")
    return window


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    dataset, size_section = TEST_ASSETS[p.test_assets]
    path = context.inputs["portfolios"]
    provenance = ken_french_provenance(path, dataset)
    content = path.read_bytes()
    begin = p.first - pd.offsets.MonthEnd(p.lag)  # the first characteristic used
    returns = parse_ken_french(
        content, provenance, frequency=Frequency.MONTHLY, section=WEIGHTING[p.weighting]
    ).data
    returns = _months(returns, begin, p.last, f"{dataset} returns")
    size = parse_ken_french_table(
        content, provenance, frequency=Frequency.MONTHLY, section=size_section
    )
    size = _months(size, begin, p.last, f"{dataset} {size_section}")
    if not size.columns.equals(returns.columns):
        raise ValidationError(f"{dataset}: the size section's portfolios differ from the returns'")
    if (size <= 0.0).to_numpy().any():
        raise ValidationError(f"{dataset} {size_section}: a size at or below zero has no log")
    factors_path = context.inputs["factors"]
    factors_provenance = ken_french_provenance(factors_path, FACTOR_FILE)
    rf = parse_ken_french(
        factors_path.read_bytes(), factors_provenance, frequency=Frequency.MONTHLY
    ).data[_RF]
    rf = _months(rf.to_frame(), p.first, p.last, FACTOR_FILE)[_RF]
    if rf.isna().any():
        raise ValidationError(f"{FACTOR_FILE}: RF is missing in {rf.index[rf.isna()][0]:%Y-%m}")
    # Months before start only hold characteristics: their returns are never regressed.
    excess = returns.sub(rf, axis=0)
    values: dict[str, pd.DataFrame] = {"log_size": size.apply(np.log)}
    characteristics = {name: values[name] for name in p.characteristics}
    result = characteristic_premia(
        excess,
        characteristics,
        lag=p.lag,
        intercept=p.intercept,
        hac_lags=p.hac_lags,
        min_assets=p.min_assets,
    )
    kept = result.gammas.index
    lagged = {name: frame.shift(p.lag) for name, frame in characteristics.items()}
    used = excess.notna()
    for frame in lagged.values():
        used &= frame.notna()
    used = used.loc[kept]
    assets = pd.DataFrame(
        {
            "mean_excess_return": excess.loc[kept].where(used).mean(),
            "pricing_error": result.pricing_errors,
            "months": result.periods_per_asset.astype(float),
            **{f"mean_{n}": f.loc[kept].where(used).mean() for n, f in lagged.items()},
        }
    ).rename_axis("asset")
    per_period = pd.concat(
        [
            result.gammas,
            result.n_assets.rename("portfolios").astype(float),
            result.r_squared,
        ],
        axis=1,
    ).rename_axis("date")
    cumulative = result.gammas.cumsum().rename_axis("date")
    skipped = result.skipped.rename_axis("date")
    tables = {
        "premia": Tagged(result.table.rename_axis("coefficient"), _TAG),
        "per_period": Tagged(per_period, _TAG),
        "cumulative": Tagged(cumulative, _TAG),
        "assets": Tagged(assets, _TAG),
        "skipped": Tagged(skipped, _TAG),
    }
    scalars = {
        "months": Tagged(float(len(kept)), _TAG),
        "skipped_months": Tagged(float(len(skipped)), _TAG),
        "mean_portfolios": Tagged(float(result.n_assets.mean()), _TAG),
        "mean_r_squared": Tagged(result.mean_r_squared, _TAG),
    }
    for name in p.characteristics:
        premium, tvalue = result.table["premium"].to_dict(), result.table["tvalue"].to_dict()
        scalars[f"{name}_premium"] = Tagged(float(premium[name]), _TAG)
        scalars[f"{name}_tvalue"] = Tagged(float(tvalue[name]), _TAG)
    facts = [describe(provenance), describe(factors_provenance)]
    notice = " ".join(
        [
            _NOTICE.format(lag=p.lag, min_assets=p.min_assets),
            *(f"Data: {fact}." for fact in facts),
            ADVICE,
        ]
    )
    return ExperimentOutput(tables=tables, scalars=scalars, notice=notice)


SCHEMA = KindSchema(
    inputs=(
        s.file(
            "portfolios",
            "Ken French test portfolios, monthly (49 or 10 industries, or 25 size and "
            "book-to-market), the zip file as downloaded.",
            "Portafogli di prova Ken French, mensili (49 o 10 settori, o 25 per dimensione e "
            "book-to-market), il file zip così come scaricato.",
        ),
        s.file(
            "factors",
            "Ken French three-factor file, monthly, for its risk-free rate; the zip as downloaded.",
            "File dei tre fattori Ken French, mensile, per il tasso privo di rischio; lo zip "
            "così come scaricato.",
        ),
    ),
    parameters=(
        s.choice(
            "test_assets",
            "The test portfolios: industries_49, industries_10 or size_bm_25.",
            "I portafogli di prova: industries_49, industries_10 o size_bm_25.",
            tuple(TEST_ASSETS),
        ),
        s.choice(
            "weighting",
            "The portfolios' value-weighted or equal-weighted returns.",
            "I rendimenti dei portafogli pesati per capitalizzazione o in parti uguali.",
            tuple(WEIGHTING),
        ),
        s.listing(
            "characteristics",
            "The characteristics each month's regression uses: log_size, the log of the "
            "portfolio's average firm size.",
            "Le caratteristiche usate dalla regressione di ogni mese: log_size, il logaritmo "
            "della dimensione media delle imprese del portafoglio.",
            s.choice("characteristic", "A characteristic.", "Una caratteristica.", CHARACTERISTICS),
        ),
        s.integer(
            "lag",
            "Months between a characteristic and the return it explains, at least 1: 0 would "
            "use a value not yet known.",
            "Mesi tra una caratteristica e il rendimento che spiega, almeno 1: con 0 si "
            "userebbe un valore non ancora noto.",
            minimum=1,
            unit="months",
        ),
        s.integer(
            "min_assets",
            "The fewest portfolios a month needs, above the number of coefficients; months with "
            "fewer are left out and listed.",
            "Il minimo di portafogli che serve in un mese, sopra il numero di coefficienti; i "
            "mesi con meno portafogli sono esclusi ed elencati.",
            minimum=1,
        ),
        s.day(
            "start",
            "First month of returns (any day of it).",
            "Primo mese dei rendimenti (un giorno qualsiasi).",
        ),
        s.day(
            "end",
            "Last month of returns (any day of it), after start's month.",
            "Ultimo mese dei rendimenti (un giorno qualsiasi), dopo il mese di inizio.",
        ),
        s.boolean(
            "intercept",
            "Whether each month's regression has an intercept.",
            "Se la regressione di ogni mese ha un'intercetta.",
        ),
        HAC_LAGS,
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Fama-MacBeth regressions on lagged characteristics of Ken French portfolios that "
        "enter and leave: premia, pricing errors, months left out, in sample"
    ),
    inputs=("portfolios", "factors"),
    needs_seed=False,
    parameters=_PARAMETERS,
    parse=_parse,
    run=_run,
    schema=SCHEMA,
)
