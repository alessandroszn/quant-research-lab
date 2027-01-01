"""Shared readers for kinds that work on a returns CSV: format, covariance and weights."""

from __future__ import annotations

import io
import itertools
import math
from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.data.user_csv import PriceType
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds._params import boolean, choice, number, table, text
from qrlab.risk.copula import CopulaFit
from qrlab.risk.covariance import (
    CovarianceEstimate,
    ewma_covariance,
    ledoit_wolf_covariance,
    sample_covariance,
)
from qrlab.risk.regimes import RegimeFit

__all__ = [
    "ADVICE",
    "COPULA_FIT_COLUMNS",
    "COVARIANCE_ESTIMATORS",
    "PRICE_RETURNS",
    "between",
    "copula_row",
    "covariance_spec",
    "estimate_covariance",
    "price_type",
    "read_returns",
    "regime_frames",
    "returns_format",
    "returns_notice",
    "weights",
]

COVARIANCE_ESTIMATORS = ("sample", "ewma", "ledoit_wolf")

COPULA_FIT_COLUMNS = (
    "nu",
    "se_nu",
    "theta",
    "se_theta",
    "loglik",
    "aic",
    "parameters",
    "observations",
    "note",
)
"""The columns of a copula fit's row, in the risk report and the future lab (16.3)."""


def between(frame: pd.DataFrame, start: date | None, end: date | None) -> pd.DataFrame:
    """Return the rows, dated at month or quarter ends, from ``start``'s month to ``end``'s."""
    first, last = (
        None if day is None else pd.Timestamp(day) + pd.offsets.MonthEnd(0) for day in (start, end)
    )
    return frame.loc[first:last]


def copula_row(fit: CopulaFit) -> dict[str, object]:
    """Return a copula fit as one row of :data:`COPULA_FIT_COLUMNS`."""
    return {
        "nu": math.nan if fit.nu is None else fit.nu,
        "se_nu": fit.std_errors.get("nu", math.nan),
        "theta": math.nan if fit.theta is None else fit.theta,
        "se_theta": fit.std_errors.get("theta", math.nan),
        "loglik": fit.loglik,
        "aic": fit.aic,
        "parameters": fit.parameters,
        "observations": fit.n,
        "note": "; ".join(fit.notes),
    }


ADVICE = "Research analytics, not investment advice."
PRICE_RETURNS = (
    "Returns declared as price returns (dividends excluded): return levels are understated by "
    "about the dividend yield; volatilities and correlations are barely affected."
)
_DECLARED = {"total_return": PriceType.TOTAL_RETURN, "price": PriceType.PRICE}


def price_type(parameters: Mapping[str, object], key: str) -> PriceType:
    """Read the declared price type of a returns file: ``"total_return"`` or ``"price"``.

    ``"nav"`` is refused: a NAV return includes the income of an accumulating fund but not of a
    distributing one, so it does not say which of the two the returns are. The declaration only
    labels the data; nothing is converted.
    """
    if parameters.get(key) == "nav":
        raise ValidationError(
            f"{key} = 'nav' does not say whether income is included: declare 'total_return' "
            "for an accumulating fund (income stays in the NAV) or 'price' for a distributing "
            "fund (income is paid out)"
        )
    return _DECLARED[choice(parameters, key, set(_DECLARED))]


def returns_notice(caveats: str | None, declared: PriceType | None) -> str | None:
    """Join a kind's caveats, the price-return sentence when it applies, and :data:`ADVICE`.

    ``declared`` is ``None`` when the run reads no returns file whose type was declared. With
    no caveats and no price returns there is no notice (``None``).
    """
    sentences = [caveats] if caveats else []
    if declared is PriceType.PRICE:
        sentences.append(PRICE_RETURNS)
    return " ".join([*sentences, ADVICE]) if sentences else None


def returns_format(parameters: Mapping[str, object], key: str = "returns_format") -> dict[str, str]:
    """Read ``{date_column, date_format, delimiter, decimal_separator}``."""
    fmt = table(
        parameters,
        key,
        required={"date_column", "date_format", "delimiter", "decimal_separator"},
        optional=set(),
    )
    return {k: text(fmt, k) if k != "delimiter" else str(fmt[k]) for k in fmt}


def read_returns(content: bytes, fmt: Mapping[str, str]) -> pd.DataFrame:
    """Read a returns CSV with an explicit format (no guessing)."""
    frame = pd.read_csv(
        io.BytesIO(content),
        sep=fmt["delimiter"],
        decimal=fmt["decimal_separator"],
        dtype={fmt["date_column"]: str},
    )
    if fmt["date_column"] not in frame.columns:
        raise ValidationError(f"no date column {fmt['date_column']!r} in the returns file")
    index = pd.to_datetime(frame.pop(fmt["date_column"]), format=fmt["date_format"])
    frame.index = pd.DatetimeIndex(index, name="date")
    return frame.astype("float64")


def covariance_spec(parameters: Mapping[str, object], key: str = "covariance") -> dict[str, object]:
    """Read ``{estimator, decay?, demean?}``; ``decay`` and ``demean`` only for ``ewma``."""
    spec = parameters[key]
    if not isinstance(spec, dict):
        raise ValidationError(f"{key} must be a table")
    name = choice(spec, "estimator", set(COVARIANCE_ESTIMATORS))
    extra = {"decay", "demean"} if name == "ewma" else set()
    require_keys(spec, required={"estimator", *extra}, optional=set(), where=key)
    out: dict[str, object] = {"estimator": name}
    if name == "ewma":
        out["decay"] = number(spec, "decay")
        out["demean"] = boolean(spec, "demean")
    return out


def estimate_covariance(returns: pd.DataFrame, spec: Mapping[str, object]) -> CovarianceEstimate:
    """Estimate the covariance of simple returns (missing values raise)."""
    common = {"kind": ReturnKind.SIMPLE, "missing": NanPolicy.RAISE}
    if spec["estimator"] == "sample":
        return sample_covariance(returns, **common)  # type: ignore[arg-type]
    if spec["estimator"] == "ewma":
        return ewma_covariance(
            returns,
            decay=float(spec["decay"]),  # type: ignore[arg-type]
            demean=bool(spec["demean"]),
            **common,  # type: ignore[arg-type]
        )
    return ledoit_wolf_covariance(returns, **common)  # type: ignore[arg-type]


def weights(table_value: Mapping[str, object], assets: list[str]) -> pd.Series:
    """Read an already parsed ``{asset = weight}`` table covering exactly ``assets``."""
    given = {str(k): number(table_value, k) for k in table_value}
    if set(given) != set(assets):
        raise ValidationError(
            "weights must cover exactly the assets of the returns file: missing "
            f"{sorted(set(assets) - set(given))}, unknown {sorted(set(given) - set(assets))}"
        )
    return pd.Series(given).reindex(assets).astype("float64")


def regime_frames(fit: RegimeFit, weights: np.ndarray | None, ppy: int) -> dict[str, pd.DataFrame]:
    """Return the regime tables of a fit, annualised with ``ppy`` periods a year (16.4).

    With ``weights``, ``regime_fit`` also gives the weighted mix's mean and volatility in each
    regime (the risk report's portfolio); without, only the durations and shares.
    """
    labels = [f"regime {r + 1}" for r in range(fit.regimes)]
    root = math.sqrt(ppy)
    rows = {}
    w = np.ones(len(fit.series)) if weights is None else weights
    for r, label in enumerate(labels):

        def mean(t: np.ndarray, m: np.ndarray, c: np.ndarray, r: int = r) -> float:
            return float(w @ m[r]) * ppy

        def vol(t: np.ndarray, m: np.ndarray, c: np.ndarray, r: int = r) -> float:
            return math.sqrt(float(w @ c[r] @ w) * ppy)

        row: dict[str, object] = {}
        if weights is not None:
            row |= {
                "mean_annual": mean(fit.transition, fit.means, fit.covariances),
                "se_mean_annual": fit.std_error(mean),
                "volatility_annual": vol(fit.transition, fit.means, fit.covariances),
                "se_volatility_annual": fit.std_error(vol),
            }
        rows[label] = row | {
            "duration_periods": float(fit.durations[r]),
            "se_duration_periods": fit.std_errors[f"duration[{r + 1}]"],
            "share": float(fit.shares[r]),
            "se_share": fit.std_errors[f"share[{r + 1}]"],
            "note": "; ".join(fit.notes) if r == 0 else "",
        }
    regime_fit = pd.DataFrame.from_dict(rows, orient="index")
    regime_fit.index.name = "regime"
    moments = []
    for r, label in enumerate(labels):
        for name in fit.series:
            moments.append({
                "regime": label,
                "series": name,
                "mean_annual": float(fit.means[r, fit.series.index(name)]) * ppy,
                "se_mean_annual": fit.std_errors[f"mean[{r + 1}] {name}"] * ppy,
                "volatility_annual": math.sqrt(
                    fit.covariances[r, fit.series.index(name), fit.series.index(name)]
                ) * root,
                "se_volatility_annual": fit.std_errors[f"vol[{r + 1}] {name}"] * root,
            })  # fmt: skip
    tables = {"regime_fit": regime_fit,
              "regime_moments": pd.DataFrame(moments).set_index("regime")}  # fmt: skip
    if len(fit.series) > 1:
        correlations = []
        for r, label in enumerate(labels):
            for a, b in itertools.combinations(fit.series, 2):
                i, j = fit.series.index(a), fit.series.index(b)
                c = fit.covariances[r]
                correlations.append({
                    "regime": label,
                    "pair": f"{a} / {b}",
                    "correlation": c[i, j] / math.sqrt(c[i, i] * c[j, j]),
                    "se_correlation": fit.std_errors[f"corr[{r + 1}] {a} / {b}"],
                })  # fmt: skip
        tables["regime_correlations"] = pd.DataFrame(correlations).set_index("regime")
    transitions = [
        {"from": labels[i], "to": labels[j], "probability": float(fit.transition[i, j]),
         "se_probability": fit.std_errors[f"p[{i + 1}->{j + 1}]"]}
        for i in range(fit.regimes) for j in range(fit.regimes)
    ]  # fmt: skip
    tables["regime_transition"] = pd.DataFrame(transitions).set_index("from")
    probabilities = pd.concat(
        [fit.smoothed.add_prefix("smoothed "), fit.filtered.add_prefix("filtered ")], axis=1
    )
    probabilities.index.name = "date"
    tables["regime_probabilities"] = probabilities
    comparison = pd.DataFrame(
        {
            "loglik": [fit.loglik_one, fit.loglik],
            "parameters": [fit.parameters_one, fit.parameters],
            "aic": [fit.aic_one, fit.aic],
            "bic": [fit.bic_one, fit.bic],
            "observations": [fit.n, fit.n],
            "starts": [1, fit.starts],
            "starts_at_best": [1, fit.reached],
        },
        index=pd.Index(["one regime", f"{fit.regimes} regimes"], name="model"),
    )
    tables["regime_comparison"] = comparison
    return tables
