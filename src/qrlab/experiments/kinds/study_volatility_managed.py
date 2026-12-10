"""Experiment kind ``study_volatility_managed``: study 1 on Ken French factor files.

Inputs: the six Ken French zip files, unchanged (``ff3_daily``, ``ff3_monthly``, ``ff5_daily``,
``ff5_monthly``, ``mom_daily``, ``mom_monthly``). When a file sits in the raw store, its
``.provenance.json`` sidecar is read and its SHA-256 checked; otherwise the provenance is the
local file. Mkt-RF, SMB and HML come from the three-factor files, RMW and CMA from the
five-factor files, Mom from the momentum files.

The optional parameter ``region`` (design note 13.3) picks whose files the six inputs are:
``us``, ``developed`` or ``europe`` (:data:`DATASETS`). Absent, the inputs are the US files,
exactly as Study 1 pre-registered them, and the report is unchanged. In the international
files the momentum column is ``WML``; the factor is still called ``Mom`` here. Which file is
which is checked through the raw store's provenance sidecars: without a sidecar, a Developed
file and a Europe file look alike (same columns), so the label is the caller's.

Monthly factor returns come from the monthly files and realised variances from the daily files,
as in Moreira and Muir (2017). The signal lag is one month. In-sample results (full-sample scale)
are tagged ``in_sample``; real-time results ``out_of_sample``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ken_french import parse_ken_french
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import boolean, choice, day, number, whole
from qrlab.experiments.kinds._studies import (
    BOOTSTRAP,
    HAC_LAGS,
    SIGNIFICANCE,
    bootstrap_settings,
    describe,
    ken_french_provenance,
    names,
    numbers,
)
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.runner import configurations_tried
from qrlab.experiments.schema import InputSpec, KindSchema
from qrlab.reporting.html import render_html
from qrlab.studies.volatility_managed import (
    BootstrapSettings,
    InSampleResult,
    OutOfSampleResult,
    best_deflated_sharpe,
    in_sample_spanning,
    in_sample_table,
    inverse_variance_signal,
    out_of_sample_comparison,
    out_of_sample_table,
    realized_variance,
)
from qrlab.studies.volatility_managed_report import build_volatility_managed_report

__all__ = ["DATASETS", "FACTORS", "INPUTS", "KIND", "REGIONS", "SCHEMA", "read_factor"]

PERIODS_PER_YEAR = 12  # monthly factor files
SIGNAL_LAG = 1  # months (design note 5.3, study 1)

INPUTS: Mapping[str, str] = {
    "ff3_daily": "F-F_Research_Data_Factors_daily",
    "ff3_monthly": "F-F_Research_Data_Factors",
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily",
    "ff5_monthly": "F-F_Research_Data_5_Factors_2x3",
    "mom_daily": "F-F_Momentum_Factor_daily",
    "mom_monthly": "F-F_Momentum_Factor",
}
"""Input name -> Ken French dataset: the US files, read when ``region`` is absent."""

REGIONS = ("us", "developed", "europe")
"""The values of ``region``."""


def _international(region: str) -> Mapping[str, str]:
    return MappingProxyType(
        {
            "ff3_daily": f"{region}_3_Factors_Daily",
            "ff3_monthly": f"{region}_3_Factors",
            "ff5_daily": f"{region}_5_Factors_Daily",
            "ff5_monthly": f"{region}_5_Factors",
            "mom_daily": f"{region}_Mom_Factor_Daily",
            "mom_monthly": f"{region}_Mom_Factor",
        }
    )


DATASETS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "us": INPUTS,
        "developed": _international("Developed"),
        "europe": _international("Europe"),
    }
)
"""Region -> input name -> Ken French dataset (design note 13.3, step 13.3b)."""

_MOMENTUM_COLUMN = {"us": "Mom", "developed": "WML", "europe": "WML"}
_REGION_FACT = {
    "us": "US (Kenneth R. French, CRSP data); daily rows are trading days",
    "developed": (
        "Developed (Kenneth R. French, Bloomberg data); daily rows are every weekday, holidays "
        "included, with zero or near-zero returns when markets are closed (they add almost "
        "nothing to a realised variance, a sum of squares)"
    ),
    "europe": (
        "Europe (Kenneth R. French, Bloomberg data); daily rows are every weekday, holidays "
        "included, with zero or near-zero returns when markets are closed (they add almost "
        "nothing to a realised variance, a sum of squares)"
    ),
}

FACTORS: Mapping[str, str] = {
    "Mkt-RF": "ff3",
    "SMB": "ff3",
    "HML": "ff3",
    "RMW": "ff5",
    "CMA": "ff5",
    "Mom": "mom",
}
"""Factor -> file family it is read from."""

_PARAMETERS = (
    "factors",
    "start",
    "end",
    "demean_daily",
    "hac_lags",
    "burn_in_months",
    "leverage_caps",
    "costs_bp",
    "significance",
    "bootstrap",
)
_OPTIONAL = ("region",)


def _kf_file(name: str, en: str, it: str) -> InputSpec:
    return s.file(
        name,
        f"Ken French {en}, for the region chosen (the US when region is absent), the zip file "
        "as downloaded.",
        f"Ken French {it}, della regione scelta (gli USA se region manca), il file zip così "
        "come scaricato.",
    )


SCHEMA = KindSchema(
    inputs=(
        _kf_file("ff3_daily", "three-factor file, daily", "file dei tre fattori, giornaliero"),
        _kf_file("ff3_monthly", "three-factor file, monthly", "file dei tre fattori, mensile"),
        _kf_file(
            "ff5_daily",
            "five-factor file (2x3), daily",
            "file dei cinque fattori (2x3), giornaliero",
        ),
        _kf_file(
            "ff5_monthly",
            "five-factor file (2x3), monthly",
            "file dei cinque fattori (2x3), mensile",
        ),
        _kf_file(
            "mom_daily", "momentum factor file, daily", "file del fattore momentum, giornaliero"
        ),
        _kf_file(
            "mom_monthly", "momentum factor file, monthly", "file del fattore momentum, mensile"
        ),
    ),
    parameters=(
        s.listing(
            "factors",
            "Factors to manage, without repeats.",
            "Fattori da gestire, senza ripetizioni.",
            s.choice("factor", "A factor.", "Un fattore.", tuple(FACTORS)),
        ),
        s.day("start", "First day of the sample.", "Primo giorno del campione."),
        s.day(
            "end",
            "Last day of the sample, after start.",
            "Ultimo giorno del campione, dopo l'inizio.",
        ),
        s.boolean(
            "demean_daily",
            "Whether daily returns are demeaned before the monthly realised variance.",
            "Se ai rendimenti giornalieri si toglie la media prima della varianza realizzata "
            "mensile.",
        ),
        HAC_LAGS,
        s.integer(
            "burn_in_months",
            "Months used only to start the real-time scaling, before the first managed return.",
            "Mesi usati solo per avviare la scalatura in tempo reale, prima del primo rendimento "
            "gestito.",
            minimum=2,
            unit="months",
        ),
        s.listing(
            "leverage_caps",
            "Caps on the managed factor's weight to try, without repeats; inf means no cap.",
            "Limiti al peso del fattore gestito da provare, senza ripetizioni; inf significa "
            "nessun limite.",
            s.number(
                "cap",
                "A positive cap, or inf for none.",
                "Un limite positivo, o inf per nessun limite.",
                minimum=0.0,
                open_minimum=True,
                allow_inf=True,
            ),
        ),
        s.listing(
            "costs_bp",
            "Transaction costs to try, per unit traded, without repeats.",
            "Costi di transazione da provare, per unità scambiata, senza ripetizioni.",
            s.number(
                "cost",
                "A cost of at least 0.",
                "Un costo non negativo.",
                minimum=0.0,
                unit="basis points",
            ),
        ),
        SIGNIFICANCE,
        BOOTSTRAP,
        s.choice(
            "region",
            "Whose factor files the six inputs are: us, developed or europe; absent, the US "
            "files, as Study 1 pre-registered them. International returns are in USD, over the "
            "US one-month T-bill, from July 1990.",
            "Di quale regione sono i sei file dei fattori: us, developed o europe; se manca, i "
            "file USA, come li ha pre-registrati lo Studio 1. I rendimenti internazionali sono in "
            "USD, rispetto al T-bill USA a un mese, da luglio 1990.",
            REGIONS,
            required=False,
        ),
    ),
)


@dataclass(frozen=True)
class _Parameters:
    factors: tuple[str, ...]
    start: date
    end: date
    demean: bool
    hac_lags: int
    burn_in: int
    caps: tuple[float, ...]
    costs: tuple[float, ...]  # per unit traded, decimals
    significance: float
    bootstrap: BootstrapSettings
    region: str | None  # None: the US files, and no region line in the report


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters, required=set(_PARAMETERS), optional=set(_OPTIONAL), where="[parameters]"
    )
    factors = names(parameters, "factors")
    unknown = sorted(set(factors) - set(FACTORS))
    if unknown:
        raise ValidationError(f"unknown factors {unknown}; known: {list(FACTORS)}")
    start, end = day(parameters, "start"), day(parameters, "end")
    if start >= end:
        raise ValidationError("start must be before end")
    caps = numbers(parameters, "leverage_caps", allow_inf=True)
    if any(not c > 0 for c in caps):
        raise ValidationError("leverage_caps must be positive (inf for no cap)")
    costs = numbers(parameters, "costs_bp", allow_inf=False)
    if any(c < 0 for c in costs):
        raise ValidationError("costs_bp must be >= 0")
    significance = number(parameters, "significance")
    if not 0.0 < significance < 1.0:
        raise ValidationError("significance must be in (0, 1)")
    return _Parameters(
        factors=factors,
        start=start,
        end=end,
        demean=boolean(parameters, "demean_daily"),
        hac_lags=whole(parameters, "hac_lags", minimum=0),
        burn_in=whole(parameters, "burn_in_months", minimum=2),
        caps=caps,
        costs=tuple(c / 1e4 for c in costs),
        significance=significance,
        bootstrap=bootstrap_settings(parameters),
        region=choice(parameters, "region", set(REGIONS)) if "region" in parameters else None,
    )


def _load(
    inputs: Mapping[str, Path], family: str, region: str
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    frames = []
    facts = []
    for frequency, suffix in ((Frequency.DAILY, "daily"), (Frequency.MONTHLY, "monthly")):
        name = f"{family}_{suffix}"
        path = inputs[name]
        provenance = ken_french_provenance(path, DATASETS[region][name])
        frames.append(parse_ken_french(path.read_bytes(), provenance, frequency=frequency).data)
        facts.append(describe(provenance))
    return frames[0], frames[1], facts


def _column(factor: str, region: str) -> str:
    return _MOMENTUM_COLUMN[region] if factor == "Mom" else factor


def read_factor(
    inputs: Mapping[str, Path], factor: str, *, region: str
) -> tuple[pd.Series, pd.Series]:
    """Return one factor's daily and monthly returns, as the kind reads them.

    Parameters
    ----------
    inputs
        Input name -> zip file; only the factor's two files (``<family>_daily`` and
        ``<family>_monthly``) are read.
    factor
        A key of :data:`FACTORS`; ``Mom`` reads the region's momentum column (``Mom`` in the
        US files, ``WML`` in the international ones).
    region
        One of :data:`REGIONS`: whose datasets the files must be.

    Returns
    -------
    tuple of pandas.Series
        Daily and monthly returns in decimals, whole files, missing values as NaN.
    """
    if factor not in FACTORS:
        raise ValidationError(f"unknown factor {factor!r}; known: {list(FACTORS)}")
    if region not in DATASETS:
        raise ValidationError(f"region must be one of {list(REGIONS)}, got {region!r}")
    daily, monthly, _ = _load(inputs, FACTORS[factor], region)
    column = _column(factor, region)
    return daily[column], monthly[column]


def _window(series: pd.Series, start: date, end: date, name: str) -> pd.Series:
    """Restrict to the months from ``start`` to ``end`` and trim leading/trailing NaN.

    NaN inside the window raises: a gap in the data is never filled or skipped silently.
    """
    first = pd.Timestamp(start).replace(day=1)
    last = pd.Timestamp(end) + pd.offsets.MonthEnd(0)
    window = series.loc[(series.index >= first) & (series.index <= last)]
    valid = window.dropna()
    if valid.empty:
        raise ValidationError(f"{name}: no data between {start} and {end}")
    trimmed = window.loc[valid.index[0] : valid.index[-1]]
    if trimmed.isna().any():
        raise ValidationError(f"{name}: missing values inside the sample window")
    return trimmed.astype("float64")


def _run(context: RunContext) -> ExperimentOutput:
    p: _Parameters = context.parameters  # type: ignore[assignment]
    rng = np.random.default_rng(int(context.seed))  # type: ignore[arg-type]
    families = sorted({FACTORS[f] for f in p.factors})
    region = p.region or "us"
    loaded = {family: _load(context.inputs, family, region) for family in families}
    in_sample: dict[str, InSampleResult] = {}
    out: list[tuple[str, OutOfSampleResult]] = []
    weights: dict[str, pd.Series] = {}
    for factor in p.factors:
        daily_frame, monthly_frame, _ = loaded[FACTORS[factor]]
        column = _column(factor, region)
        daily = _window(daily_frame[column], p.start, p.end, f"{factor} daily")
        monthly = _window(monthly_frame[column], p.start, p.end, f"{factor} monthly")
        signal = inverse_variance_signal(realized_variance(daily, demean=p.demean), lag=SIGNAL_LAG)
        in_sample[factor] = in_sample_spanning(
            monthly, signal, hac_lags=p.hac_lags, periods_per_year=PERIODS_PER_YEAR
        )
        for cap in p.caps:
            for cost in p.costs:
                result = out_of_sample_comparison(
                    monthly,
                    signal,
                    burn_in=p.burn_in,
                    cap=cap,
                    cost_per_unit=cost,
                    hac_lags=p.hac_lags,
                    periods_per_year=PERIODS_PER_YEAR,
                    bootstrap=p.bootstrap,
                    rng=rng,
                )
                out.append((factor, result))
                weights[f"{factor} cap {cap:g}"] = result.weights
    config = context.config
    tried = configurations_tried(config.output_dir.parent, config.name, including=config.hash)
    deflated = best_deflated_sharpe(out, configurations=tried)
    in_table = in_sample_table(in_sample, significance=p.significance)
    out_table = out_of_sample_table(out, significance=p.significance)
    facts = [
        ("Sample window", f"{p.start.isoformat()} to {p.end.isoformat()}"),
        (
            "Specification",
            f"signal lag {SIGNAL_LAG} month; demeaned daily returns: {p.demean}; HAC lags "
            f"{p.hac_lags}; burn-in {p.burn_in} months; caps {list(p.caps)}; costs (bp) "
            f"{[round(c * 1e4, 6) for c in p.costs]}",
        ),
        ("Configurations tried", str(tried)),
        *(
            [
                (
                    "Region",
                    f"{_REGION_FACT[region]}; returns in USD, RF the US one-month T-bill; "
                    f"momentum column {_MOMENTUM_COLUMN[region]}",
                )
            ]
            if p.region is not None
            else []
        ),
        *(("Data", line) for family in families for line in loaded[family][2]),
    ]
    report = build_volatility_managed_report(
        title=f"Study 1: volatility-managed factors ({config.name})",
        hypothesis=config.hypothesis,
        facts=facts,
        in_sample=in_table,
        out_of_sample=out_table,
        deflated=deflated,
        significance=p.significance,
    )
    scalars: dict[str, Tagged] = {
        "configurations_tried": Tagged(float(tried), "descriptive"),
        "in_sample_alpha_rejections_holm": Tagged(
            float((in_table["alpha_holm"] <= p.significance).sum()), "in_sample"
        ),
        "out_of_sample_rejections_holm": Tagged(
            float((out_table["holm"] <= p.significance).sum()), "out_of_sample"
        ),
    }
    if deflated is not None:
        label, dsr, n_trials = deflated
        scalars["dsr_best_variant"] = Tagged(label, "out_of_sample")
        scalars["dsr_probability"] = Tagged(dsr.probability, "out_of_sample")
        scalars["dsr_trials"] = Tagged(float(n_trials), "out_of_sample")
    return ExperimentOutput(
        tables={
            "in_sample": Tagged(in_table, "in_sample"),
            "out_of_sample": Tagged(out_table, "out_of_sample"),
            "weights": Tagged(pd.DataFrame(weights), "out_of_sample"),
        },
        scalars=scalars,
        report_html=render_html(report),
    )


KIND = ExperimentKind(
    name="study_volatility_managed",
    description="Study 1: volatility-managed factors, in sample and in real time after costs",
    inputs=tuple(INPUTS),
    needs_seed=True,
    parameters=_PARAMETERS,
    optional_parameters=_OPTIONAL,
    parse=_parse,
    run=_run,
    schema=SCHEMA,
)
