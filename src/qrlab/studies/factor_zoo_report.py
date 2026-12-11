"""HTML report of study 3 (the factor zoo): original-sample and later results kept apart.

The second round (design note 13.4) adds a section on calendar time (H5) and one on data
categories (H6) when the kind computes them; the Romano-Wolf counts (H4) arrive as one more row
of the counts tables. Without them the report is the first round's, unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.reporting.formatting import Language, format_number, format_percent, style_for
from qrlab.reporting.html import Report, Section
from qrlab.reporting.tables import Table
from qrlab.studies.factor_zoo import CategoryDecay, Decay

__all__ = ["build_factor_zoo_report"]

_STYLE = style_for(Language.EN)
_REFERENCES = (
    "Chen, A. Y. and Zimmermann, T. (2022), Open source cross-sectional asset pricing, Critical "
    "Finance Review 11(2). Data: Open Source Asset Pricing, CC BY 4.0.",
    "Harvey, C. R., Liu, Y. and Zhu, H. (2016), ... and the cross-section of expected returns, "
    "Review of Financial Studies 29(1).",
    "McLean, R. D. and Pontiff, J. (2016), Does academic research destroy stock return "
    "predictability?, Journal of Finance 71(1).",
)


def build_factor_zoo_report(
    *,
    title: str,
    hypothesis: str,
    facts: Sequence[tuple[str, str]],
    counts_in_sample: pd.DataFrame,
    counts_post_publication: pd.DataFrame,
    decay: Decay,
    composites: pd.DataFrame,
    time_effects: pd.DataFrame | None = None,
    categories: CategoryDecay | None = None,
) -> Report:
    """Assemble the report from the tables of :mod:`qrlab.studies.factor_zoo`.

    ``time_effects`` (one row per specification) and ``categories`` add the second round's
    sections when given.
    """
    if counts_in_sample.empty or composites.empty:
        raise ValidationError("the report needs the in-sample counts and the composites")
    later: tuple[Section, ...] = ()
    if time_effects is not None:
        later += (_time_effects_section(time_effects),)
    if categories is not None:
        later += (_categories_section(categories),)
    return Report(
        title=title,
        language=Language.EN,
        facts=(("Hypothesis", hypothesis), *facts),
        warnings=(
            "In-sample tests use each original paper's sample and sign: they are biased upward "
            "by construction (the predictor was published because it worked there).",
            "Gross long-short returns of paper portfolios: no trading costs.",
        ),
        sections=(
            _counts_section(
                "Original samples: how many predictors are significant (H1)",
                counts_in_sample,
                "Each predictor's mean long-short return over its original sample, Newey-West "
                "t-statistic, two-sided p-value; corrections across the predictors tested.",
            ),
            _decay_section(decay),
            *later,
            _composites_section(composites),
            _counts_section(
                "After publication: the same counts (context, not a hypothesis)",
                counts_post_publication,
                "Same tests on each predictor's post-publication months.",
            ),
        ),
        footer=("Research analytics, not investment advice.", *_REFERENCES),
    )


def _counts_section(title: str, counts: pd.DataFrame, note: str) -> Section:
    rows = tuple(
        (
            str(rule),
            str(int(row["significant"])),
            str(int(row["positive"])),
            str(int(row["tested"])),
            _pct(row["share"]),
        )
        for rule, row in counts.iterrows()
    )
    table = Table(
        title=title,
        columns=("Rule", "Significant", "Of which positive", "Tested", "Share"),
        rows=rows,
        align=("left", "right", "right", "right", "right"),
        notes=(note,),
    )
    return Section(title=title, paragraphs=(), tables=(table,), figures=())


def _decay_section(d: Decay) -> Section:
    rows = (
        (
            "Post-sample",
            _pct(d.beta_post_sample, 3),
            _pct(d.se_post_sample, 3),
            _num(d.p_post_sample, 4),
            _pct(d.decay_post_sample, 1),
        ),
        (
            "Post-publication",
            _pct(d.beta_post_publication, 3),
            _pct(d.se_post_publication, 3),
            _num(d.p_post_publication, 4),
            _pct(d.decay_post_publication, 1),
        ),
        (
            "Post-publication minus post-sample",
            _pct(d.difference, 3),
            "",
            _num(d.p_difference, 4),
            "",
        ),
    )
    table = Table(
        title="McLean-Pontiff decay (H2)",
        columns=("Coefficient", "Estimate / month", "Std. error", "p", "Decay of in-sample mean"),
        rows=rows,
        align=("left", "right", "right", "right", "right"),
        notes=(
            f"Predictor fixed effects, errors clustered by month. {d.nobs} predictor-months, "
            f"{d.n_predictors} predictors, {d.n_months} months; pooled in-sample mean "
            f"{_pct(d.in_sample_mean, 3)} per month.",
        ),
    )
    return Section(
        title="Decay after the sample and after publication (H2)",
        paragraphs=(),
        tables=(table,),
        figures=(),
    )


def _time_effects_section(frame: pd.DataFrame) -> Section:
    rows = tuple(
        (
            str(name),
            _pct(row["beta_post_sample"], 3),
            _pct(row["beta_post_publication"], 3),
            _pct(row["se_post_publication"], 3),
            _num(row["p_post_publication"], 4),
            _pct(row["decay_post_publication"], 1),
            _pct(row["trend"], 3) if math.isfinite(float(row["trend"])) else "",
            _num(row["trend_p"], 4) if math.isfinite(float(row["trend_p"])) else "",
        )
        for name, row in frame.iterrows()
    )
    table = Table(
        title="Decay with calendar time controlled (H5)",
        columns=(
            "Specification",
            "Post-sample / month",
            "Post-publication / month",
            "Std. error",
            "p",
            "Decay after publication",
            "Trend / decade",
            "Trend p",
        ),
        rows=rows,
        align=("left", "right", "right", "right", "right", "right", "right", "right"),
        notes=(
            "Second round, pre-registered in design note 13.4 after the first round's results "
            "had been seen. Errors clustered by month in every specification.",
            "Trend: predictor effects plus a linear calendar trend in decades (McLean and "
            "Pontiff's robustness check). Month effects: predictor and month fixed effects, so "
            "the coefficients compare predictors in different phases within the same month.",
            "H5 holds for a specification if its post-publication coefficient is negative with "
            "a two-sided p at or below the significance level.",
        ),
    )
    return Section(title="Calendar time (H5)", paragraphs=(), tables=(table,), figures=())


def _categories_section(result: CategoryDecay) -> Section:
    rows = tuple(
        (
            str(group),
            str(int(row["predictors"])),
            _pct(row["in_sample_mean"], 3),
            _pct(row["beta_post_publication"], 3),
            _pct(row["se_post_publication"], 3),
            _num(row["p_post_publication"], 4),
            _pct(row["decay_post_publication"], 1),
        )
        for group, row in result.table.iterrows()
    )
    w = result.wald
    table = Table(
        title="Decay by data category (H6)",
        columns=(
            "Group",
            "Predictors",
            "In-sample mean / month",
            "Post-publication / month",
            "Std. error",
            "p",
            "Decay after publication",
        ),
        rows=rows,
        align=("left", "right", "right", "right", "right", "right", "right"),
        notes=(
            "One regression: predictor fixed effects, post-sample and post-publication dummies "
            "per group, errors clustered by month. Decay is the coefficient over the group's "
            "pooled in-sample mean. Second round, pre-registered in design note 13.4.",
            f"Wald test that the post-publication coefficients are equal: {w.df_num} "
            f"restrictions, F({w.df_num}, {w.df_den}) = {_num(w.f)}, p = {_num(w.pvalue, 4)}. "
            "Not rejecting is not evidence that the decays are equal.",
        ),
    )
    return Section(title="Decay by data category (H6)", paragraphs=(), tables=(table,), figures=())


def _composites_section(frame: pd.DataFrame) -> Section:
    rows = tuple(
        (
            str(phase).replace("_", " "),
            f"{row['start']} to {row['end']}",
            str(int(row["months"])),
            _num(row["average_predictors"], 1),
            _pct(row["mean"], 3),
            _num(row["t"]),
            _num(row["p"], 4),
        )
        for phase, row in frame.iterrows()
    )
    table = Table(
        title="Equal-weighted composite by phase (H3)",
        columns=("Phase", "Months", "N", "Predictors / month", "Mean / month", "t (HAC)", "p"),
        rows=rows,
        align=("left", "left", "right", "right", "right", "right", "right"),
        notes=("Each month, the average long-short return of the predictors in that phase.",),
    )
    return Section(title="Composites (H3)", paragraphs=(), tables=(table,), figures=())


def _num(value: object, decimals: int = 2) -> str:
    number = float(value)  # type: ignore[arg-type]
    return format_number(number, decimals, style=_STYLE) if math.isfinite(number) else "n/a"


def _pct(value: object, decimals: int = 2) -> str:
    number = float(value)  # type: ignore[arg-type]
    return format_percent(number, decimals, style=_STYLE) if math.isfinite(number) else "n/a"
