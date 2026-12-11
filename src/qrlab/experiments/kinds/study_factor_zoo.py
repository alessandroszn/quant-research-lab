"""Experiment kind ``study_factor_zoo``: study 3 on Open Source Asset Pricing files.

Predictors with more than 1 % missing months inside their series are excluded and listed
(approved deviation from the design note, which stopped the run).

Inputs: ``ls_returns`` (``PredictorLSretWide.parquet``, needs ``qrlab[parquet]``) and
``signal_doc`` (``SignalDoc.csv``). Predictors are the signals with ``Cat.Signal = Predictor``
whose ``Predictability in OP`` is one of ``categories``. Returns after ``end`` are not used.

Original-sample tests are tagged ``in_sample``; post-sample and post-publication results, the
decay regression and the later composites ``out_of_sample``.

Second round (design note ``docs/design/13.4-factor-zoo-again.md``), three optional parameters,
each off when absent:

- ``romano_wolf = { block_length, n_resamples }``: Romano-Wolf tests of the predictors in their
  original samples (``in_sample``) and after publication (``out_of_sample``), one more row of
  each counts table; ``[experiment] seed`` is then required, and refused otherwise.
- ``time_effects``: ``"trend"`` and/or ``"month"``, the decay regression with a calendar trend
  or month fixed effects (``out_of_sample``).
- ``category_groups``: the ``Cat.Data`` values with a group of their own, the rest pooled as
  ``Other``; decay per group and a Wald test of equal post-publication decay
  (``out_of_sample``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.data.open_asset_pricing import (
    SOURCE,
    TERMS,
    parse_long_short_returns,
    parse_signal_doc,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import day, number, table, whole
from qrlab.experiments.kinds._studies import (
    HAC_LAGS,
    SIGNIFICANCE,
    describe,
    names,
    raw_provenance,
)
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.runner import configurations_tried
from qrlab.experiments.schema import KindSchema
from qrlab.reporting.html import render_html
from qrlab.studies.factor_zoo import (
    MAX_GAP_SHARE,
    CategoryDecay,
    Decay,
    composites,
    decay_by_category,
    decay_regression,
    decay_with_month_effects,
    decay_with_trend,
    gap_shares,
    long_panel,
    predictor_tests,
    romano_wolf_counts,
    significance_counts,
)
from qrlab.studies.factor_zoo_report import build_factor_zoo_report

__all__ = ["INPUTS", "KIND", "SCHEMA"]

INPUTS: Mapping[str, str] = {"ls_returns": "long_short_returns", "signal_doc": "signal_doc"}
"""Input name -> OSAP dataset."""

_PARAMETERS = (
    "categories",
    "end",
    "hac_lags",
    "min_months",
    "hlz_threshold",
    "significance",
)
_OPTIONAL = ("romano_wolf", "time_effects", "category_groups")
_TIME_EFFECTS = ("trend", "month")
_POOLED = "Other"
_MIN_RESAMPLES = 100

SCHEMA = KindSchema(
    inputs=(
        s.file(
            "ls_returns",
            "Open Source Asset Pricing long-short returns of every predictor "
            "(PredictorLSretWide.parquet), as downloaded.",
            "Rendimenti long-short di ogni predittore di Open Source Asset Pricing "
            "(PredictorLSretWide.parquet), così come scaricati.",
        ),
        s.file(
            "signal_doc",
            "Open Source Asset Pricing documentation of the signals (SignalDoc.csv), as "
            "downloaded.",
            "Documentazione dei segnali di Open Source Asset Pricing (SignalDoc.csv), così come "
            "scaricata.",
        ),
    ),
    parameters=(
        s.listing(
            "categories",
            "Values of 'Predictability in OP' whose predictors are studied, e.g. 1_clear.",
            "Valori di 'Predictability in OP' dei predittori da studiare, ad esempio 1_clear.",
            s.text("category", "A category.", "Una categoria."),
        ),
        s.day(
            "end",
            "Last day of the sample; returns after its month are not used.",
            "Ultimo giorno del campione; i rendimenti dopo il suo mese non sono usati.",
        ),
        HAC_LAGS,
        s.integer(
            "min_months",
            "Fewest months a predictor needs in a phase to be tested in it.",
            "Numero minimo di mesi che un predittore deve avere in una fase per esservi testato.",
            minimum=3,
            unit="months",
        ),
        s.number(
            "hlz_threshold",
            "t-statistic a predictor must exceed under the Harvey-Liu-Zhu rule (e.g. 3).",
            "Statistica t che un predittore deve superare secondo la regola di Harvey, Liu e Zhu "
            "(ad esempio 3).",
            minimum=0.0,
            open_minimum=True,
        ),
        SIGNIFICANCE,
        s.table(
            "romano_wolf",
            "Second round: Romano-Wolf tests of the predictors, in their original samples and "
            "after publication; needs [experiment] seed.",
            "Secondo giro: test di Romano-Wolf sui predittori, nei campioni originali e dopo la "
            "pubblicazione; richiede [experiment] seed.",
            (
                s.integer(
                    "block_length",
                    "Block length of the joint circular bootstrap of the months.",
                    "Lunghezza dei blocchi del bootstrap circolare congiunto dei mesi.",
                    minimum=1,
                    unit="months",
                ),
                s.integer(
                    "n_resamples",
                    "Number of bootstrap resamples, at least 100.",
                    "Numero di ricampionamenti bootstrap, almeno 100.",
                    minimum=_MIN_RESAMPLES,
                    unit="resamples",
                ),
            ),
            required=False,
        ),
        s.listing(
            "time_effects",
            "Second round: the decay regression with a calendar trend (trend) and/or month "
            "fixed effects (month).",
            "Secondo giro: la regressione del calo con un trend di calendario (trend) e/o "
            "effetti fissi per mese (month).",
            s.choice("effect", "A control.", "Un controllo.", _TIME_EFFECTS),
            required=False,
        ),
        s.listing(
            "category_groups",
            "Second round: Cat.Data values with a group of their own (the rest are pooled as "
            "Other), for decay by category.",
            "Secondo giro: valori di Cat.Data con un gruppo proprio (gli altri sono raggruppati "
            "come Other), per il calo per categoria.",
            s.text("category", "A Cat.Data value.", "Un valore di Cat.Data."),
            required=False,
        ),
    ),
)


@dataclass(frozen=True)
class _RomanoWolf:
    block_length: int
    n_resamples: int


@dataclass(frozen=True)
class _Parameters:
    categories: tuple[str, ...]
    end: date
    hac_lags: int
    min_months: int
    hlz_threshold: float
    significance: float
    romano_wolf: _RomanoWolf | None = None
    time_effects: tuple[str, ...] | None = None
    category_groups: tuple[str, ...] | None = None


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters, required=set(_PARAMETERS), optional=set(_OPTIONAL), where="[parameters]"
    )
    significance = number(parameters, "significance")
    if not 0.0 < significance < 1.0:
        raise ValidationError("significance must be in (0, 1)")
    threshold = number(parameters, "hlz_threshold")
    if not threshold > 0:
        raise ValidationError("hlz_threshold must be positive")
    return _Parameters(
        categories=names(parameters, "categories"),
        end=day(parameters, "end"),
        hac_lags=whole(parameters, "hac_lags", minimum=0),
        min_months=whole(parameters, "min_months", minimum=3),
        hlz_threshold=threshold,
        significance=significance,
        romano_wolf=_romano_wolf(parameters) if "romano_wolf" in parameters else None,
        time_effects=_time_effects(parameters) if "time_effects" in parameters else None,
        category_groups=_groups(parameters) if "category_groups" in parameters else None,
    )


def _romano_wolf(parameters: Mapping[str, object]) -> _RomanoWolf:
    settings = table(
        parameters, "romano_wolf", required={"block_length", "n_resamples"}, optional=set()
    )
    return _RomanoWolf(
        block_length=whole(settings, "block_length", minimum=1),
        n_resamples=whole(settings, "n_resamples", minimum=_MIN_RESAMPLES),
    )


def _time_effects(parameters: Mapping[str, object]) -> tuple[str, ...]:
    effects = names(parameters, "time_effects")
    unknown = [e for e in effects if e not in _TIME_EFFECTS]
    if unknown:
        raise ValidationError(f"time_effects must be among {list(_TIME_EFFECTS)}, got {unknown}")
    return effects


def _groups(parameters: Mapping[str, object]) -> tuple[str, ...]:
    groups = names(parameters, "category_groups")
    if _POOLED in groups:
        raise ValidationError(
            f"category_groups must not name {_POOLED!r}: it is the group the rest are pooled in"
        )
    return groups


def _run(context: RunContext) -> ExperimentOutput:
    p: _Parameters = context.parameters  # type: ignore[assignment]
    facts = []
    files = {}
    for name, dataset in INPUTS.items():
        path = context.inputs[name]
        provenance = raw_provenance(path, source=SOURCE, dataset=dataset, terms=TERMS)
        facts.append(describe(provenance))
        files[name] = (path.read_bytes(), provenance)
    doc = parse_signal_doc(*files["signal_doc"])
    returns = parse_long_short_returns(*files["ls_returns"]).data
    returns = returns.loc[returns.index <= pd.Timestamp(p.end) + pd.offsets.MonthEnd(0)]
    chosen = doc[
        (doc["Cat.Signal"] == "Predictor") & doc["Predictability in OP"].isin(p.categories)
    ]
    if chosen.empty:
        raise ValidationError(f"no predictors in categories {list(p.categories)}")
    missing = sorted(set(chosen.index) - set(returns.columns))
    if missing:
        raise ValidationError(f"no returns for predictors {missing[:5]} ({len(missing)} in all)")
    # Approved deviation: series with more than MAX_GAP_SHARE missing months inside them are
    # excluded and listed, instead of stopping the run.
    shares = gap_shares(returns[list(chosen.index)])
    excluded = shares[shares > MAX_GAP_SHARE].sort_values(ascending=False)
    selected = chosen.drop(index=excluded.index)
    if selected.empty:
        raise ValidationError("every selected predictor has too many missing months")
    panel = long_panel(returns, selected)
    tests = {
        phase: predictor_tests(panel, phase=phase, hac_lags=p.hac_lags, min_months=p.min_months)
        for phase in ("in_sample", "post_sample", "post_publication")
    }
    counts_in = significance_counts(
        tests["in_sample"], significance=p.significance, hlz_threshold=p.hlz_threshold
    )
    counts_pub = significance_counts(
        tests["post_publication"], significance=p.significance, hlz_threshold=p.hlz_threshold
    )
    decay = decay_regression(panel)
    composite = composites(panel, hac_lags=p.hac_lags)
    second = _second_round(context, p, panel, selected)
    if second.romano_wolf:
        counts_in = pd.concat([counts_in, second.romano_wolf["in_sample"][1]])
        counts_pub = pd.concat([counts_pub, second.romano_wolf["post_publication"][1]])
    gaps = panel.groupby("predictor")["gaps"].first()
    config = context.config
    tried = configurations_tried(config.output_dir.parent, config.name, including=config.hash)
    report = build_factor_zoo_report(
        title=f"Study 3: the factor zoo ({config.name})",
        hypothesis=config.hypothesis,
        facts=[
            (
                "Universe",
                f"{len(selected)} predictors with Predictability in OP in {list(p.categories)}",
            ),
            (
                "Excluded for missing months",
                ", ".join(f"{name} ({share:.1%})" for name, share in excluded.items()) or "none",
            ),
            (
                "Specification",
                f"returns up to {p.end.isoformat()}; Newey-West lags {p.hac_lags}; at least "
                f"{p.min_months} months per tested phase; HLZ threshold t > "
                f"{p.hlz_threshold:g}; significance {p.significance:g}; post-publication from "
                "January after the publication year",
            ),
            (
                "Missing months inside series",
                f"{int(gaps.sum())} in all, in {int((gaps > 0).sum())} predictors (left out)",
            ),
            ("Configurations tried", str(tried)),
            *second.facts,
            *(("Data", line) for line in facts),
        ],
        counts_in_sample=counts_in,
        counts_post_publication=counts_pub,
        decay=decay,
        composites=composite,
        time_effects=second.time_effects,
        categories=second.categories,
    )
    by_predictor = (
        tests["in_sample"]
        .add_prefix("in_")
        .join(tests["post_sample"].add_prefix("post_sample_"), how="outer")
        .join(tests["post_publication"].add_prefix("post_pub_"), how="outer")
        .join(selected[["Authors", "Year", "SampleStartYear", "SampleEndYear"]], how="left")
    )
    decay_frame = pd.DataFrame([vars(decay)])
    later = composite.drop(index="in_sample")
    scalars: dict[str, Tagged] = {
        "configurations_tried": Tagged(float(tried), "descriptive"),
        "predictors": Tagged(float(len(selected)), "descriptive"),
        "excluded_for_gaps": Tagged(float(len(excluded)), "descriptive"),
        "decay_post_sample": Tagged(decay.decay_post_sample, "out_of_sample"),
        "decay_post_publication": Tagged(decay.decay_post_publication, "out_of_sample"),
        "p_post_publication": Tagged(decay.p_post_publication, "out_of_sample"),
    }
    # decay_regression has already required in-sample and post-publication months.
    means = composite["mean"].astype("float64")
    scalars["composite_post_publication_mean"] = Tagged(
        float(means["post_publication"]), "out_of_sample"
    )
    tables = {
        "in_sample_tests": Tagged(tests["in_sample"], "in_sample"),
        "in_sample_counts": Tagged(counts_in, "in_sample"),
        "post_publication_counts": Tagged(counts_pub, "out_of_sample"),
        "by_predictor": Tagged(by_predictor, "out_of_sample"),
        "decay": Tagged(decay_frame, "out_of_sample"),
        "composites_later": Tagged(later, "out_of_sample"),
        "composite_in_sample": Tagged(composite.loc[["in_sample"]], "in_sample"),
    }
    tables.update(second.tables)
    scalars.update(second.scalars)
    return ExperimentOutput(tables=tables, scalars=scalars, report_html=render_html(report))


@dataclass(frozen=True)
class _SecondRound:
    """What the optional parameters add (all empty when none is given)."""

    facts: tuple[tuple[str, str], ...]
    tables: dict[str, Tagged]
    scalars: dict[str, Tagged]
    romano_wolf: dict[str, tuple[pd.DataFrame, pd.DataFrame]]
    time_effects: pd.DataFrame | None
    categories: CategoryDecay | None


def _second_round(
    context: RunContext, p: _Parameters, panel: pd.DataFrame, selected: pd.DataFrame
) -> _SecondRound:
    facts: list[tuple[str, str]] = []
    tables: dict[str, Tagged] = {}
    scalars: dict[str, Tagged] = {}
    tests: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    if any(x is not None for x in (p.romano_wolf, p.time_effects, p.category_groups)):
        facts.append(
            (
                "Second round",
                "hypotheses H4-H6 pre-registered in design note 13.4 (2026-12-10), after the "
                "first round's results (H1-H3) had been seen",
            )
        )
    if p.romano_wolf is not None:
        rw = p.romano_wolf
        rng = np.random.default_rng(context.seed)
        for phase, tag in (("in_sample", "in_sample"), ("post_publication", "out_of_sample")):
            tests[phase] = romano_wolf_counts(
                panel,
                phase=phase,
                hac_lags=p.hac_lags,
                min_months=p.min_months,
                block_length=rw.block_length,
                n_resamples=rw.n_resamples,
                rng=rng,
                significance=p.significance,
            )
            tables[f"romano_wolf_{phase}"] = Tagged(tests[phase][0], tag)
        thin = sum(int(frame["thin_draws"].sum()) for frame, _ in tests.values())
        scalars["romano_wolf_thin_draws"] = Tagged(float(thin), "descriptive")
        facts.append(
            (
                "Romano-Wolf",
                f"joint circular block bootstrap of the months, block length {rw.block_length}, "
                f"{rw.n_resamples} resamples, seed {context.seed}; HAC lags {p.hac_lags} on the "
                f"sample and on each draw; {thin} draws too thin to studentize, counted against "
                "rejection",
            )
        )
    time_effects = None
    if p.time_effects is not None:
        time_effects = _time_effects_frame(panel, p.time_effects)
        tables["decay_time_effects"] = Tagged(time_effects, "out_of_sample")
        for effect, row in (("trend", "trend"), ("month", "month effects")):
            if effect in p.time_effects:
                beta = float(time_effects["beta_post_publication"][row])
                pvalue = float(time_effects["p_post_publication"][row])
                supported = beta < 0 and pvalue <= p.significance
                scalars[f"H5_{effect}_supported"] = Tagged(float(supported), "out_of_sample")
    categories = None
    if p.category_groups is not None:
        groups, order = _category_groups(selected, p.category_groups)
        categories = decay_by_category(panel, groups, order=order)
        tables["decay_by_category"] = Tagged(categories.table, "out_of_sample")
        scalars["category_wald_f"] = Tagged(categories.wald.f, "out_of_sample")
        scalars["category_wald_p"] = Tagged(categories.wald.pvalue, "out_of_sample")
    return _SecondRound(
        facts=tuple(facts),
        tables=tables,
        scalars=scalars,
        romano_wolf=tests,
        time_effects=time_effects,
        categories=categories,
    )


def _time_effects_frame(panel: pd.DataFrame, effects: tuple[str, ...]) -> pd.DataFrame:
    """One row per specification: the first round's, then the trend and the month effects."""
    nan = float("nan")
    rows: dict[str, dict[str, float]] = {
        "predictor effects": _row(decay_regression(panel), nan, nan, nan)
    }
    if "trend" in effects:
        decay, trend = decay_with_trend(panel)
        rows["trend"] = _row(decay, trend.beta, trend.std_error, trend.pvalue)
    if "month" in effects:
        rows["month effects"] = _row(decay_with_month_effects(panel), nan, nan, nan)
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "specification"
    return frame


def _row(decay: Decay, trend: float, trend_se: float, trend_p: float) -> dict[str, float]:
    return {
        **{k: float(v) for k, v in vars(decay).items()},
        "trend": trend,
        "trend_se": trend_se,
        "trend_p": trend_p,
    }


def _category_groups(
    selected: pd.DataFrame, named: tuple[str, ...]
) -> tuple[pd.Series, tuple[str, ...]]:
    """Map each predictor to its Cat.Data value if named, else to the pooled group."""
    data = selected["Cat.Data"]
    if data.isna().any():
        missing = sorted(map(str, data[data.isna()].index))
        raise ValidationError(f"predictors without a Cat.Data value: {missing[:5]}")
    present = set(data)
    for value in named:
        if value not in present:
            raise ValidationError(
                f"category_groups: {value!r} is not a Cat.Data value of the selected predictors "
                f"({sorted(present)})"
            )
    groups = data.where(data.isin(named), _POOLED).astype(str)
    order = named + ((_POOLED,) if (groups == _POOLED).any() else ())
    return groups, order


KIND = ExperimentKind(
    name="study_factor_zoo",
    description="Study 3: the factor zoo, multiple testing and post-publication decay",
    inputs=tuple(INPUTS),
    needs_seed=False,
    parameters=_PARAMETERS,
    parse=_parse,
    run=_run,
    optional_parameters=_OPTIONAL,
    schema=SCHEMA,
    seed_needed=lambda parameters: getattr(parameters, "romano_wolf", None) is not None,
    seed_when="with romano_wolf",
)
