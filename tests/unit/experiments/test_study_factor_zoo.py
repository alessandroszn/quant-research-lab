"""Kind ``study_factor_zoo`` end to end on synthetic OSAP-format files."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.study_factor_zoo import INPUTS


def _write_files(folder: Path, rng: np.random.Generator, *, gap: bool = False) -> dict[str, Path]:
    """Twelve predictors, 1970-2020, returns in percent that halve after publication."""
    months = pd.date_range("1970-01-31", "2020-12-31", freq="ME")
    doc_rows: list[dict[str, object]] = []
    columns: dict[str, pd.Series] = {}
    for i in range(12):
        start, end, year = 1970 + i, 1990 + i, 1995 + i
        name = f"P{i:02d}"
        years = months.year
        mean = np.where(years <= end, 0.8, np.where(years <= year, 0.6, 0.4))
        series = mean + 3.0 * rng.standard_normal(len(months))
        values = pd.Series(series, index=months)
        if i % 2:  # odd predictors start in 1972: series of different lengths
            values.loc[months.year < 1972] = np.nan
        columns[name] = values.round(4)
        doc_rows.append(
            {
                "Acronym": name,
                "Cat.Signal": "Predictor",
                "Predictability in OP": "1_clear" if i < 9 else "2_likely",
                "Authors": f"Author {i}",
                "Year": year,
                "Journal": "JF",
                "LongDescription": f"Predictor {i}",
                "Cat.Data": ("Accounting", "Price", "Analyst", "Trading")[i % 4],
                "SampleStartYear": start,
                "SampleEndYear": end,
                "Sign": 1.0,
            }
        )
    doc_rows.append(
        {
            "Acronym": "Placebo",
            "Cat.Signal": "Placebo",
            "Predictability in OP": "4_not",
            "Authors": "x",
            "Year": None,
            "Journal": "x",
            "LongDescription": "x",
            "Cat.Data": "x",
            "SampleStartYear": None,
            "SampleEndYear": None,
            "Sign": 1.0,
        }
    )
    wide = pd.DataFrame(columns, index=months)
    if gap:
        wide.iloc[100:110, 0] = np.nan
    wide.insert(0, "date", months.date)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "ls_returns": folder / "PredictorLSretWide.parquet",
        "signal_doc": folder / "SignalDoc.csv",
    }
    wide.to_parquet(paths["ls_returns"], index=False)
    pd.DataFrame(doc_rows).to_csv(paths["signal_doc"], index=False)
    return paths


PARAMETERS = """
[parameters]
categories = ["1_clear"]
end = 2020-12-31
hac_lags = 6
min_months = 12
hlz_threshold = 3.0
significance = 0.05
"""


def _config(
    tmp: Path,
    paths: dict[str, Path],
    *,
    out: str = "run",
    extra: str = "",
    seed: int | None = None,
    replace: Mapping[str, str] | None = None,
) -> Path:
    inputs = "\n".join(f'{k} = "{v.as_posix()}"' for k, v in paths.items())
    body = PARAMETERS
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    body += extra
    seed_line = "" if seed is None else f"seed = {seed}\n"
    text = (
        '[experiment]\nname = "zoo"\nkind = "study_factor_zoo"\n'
        'hypothesis = "Returns fall after the sample and after publication"\n'
        f"{seed_line}\n"
        f"[inputs]\n{inputs}\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"zoo-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_kind_inputs() -> None:
    kind = KINDS["study_factor_zoo"]
    assert kind.inputs == tuple(INPUTS)
    assert not kind.needs_seed


def test_study_runs_end_to_end_through_the_cli(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    assert main(["run", str(_config(tmp_path, paths))]) == 0
    out = tmp_path / "results" / "run"
    record = _record(out)
    assert_labelled(record, out)
    assert record["status"] == "success", record["error"]
    outputs = record["outputs"]
    assert outputs["in_sample_tests.csv"]["tag"] == "in_sample"  # type: ignore[index]
    assert outputs["in_sample_counts.csv"]["tag"] == "in_sample"  # type: ignore[index]
    assert outputs["composite_in_sample.csv"]["tag"] == "in_sample"  # type: ignore[index]
    for name in (
        "decay.csv",
        "post_publication_counts.csv",
        "by_predictor.csv",
        "composites_later.csv",
    ):
        assert outputs[name]["tag"] == "out_of_sample"  # type: ignore[index]
    tests = pd.read_csv(out / "in_sample_tests.csv", index_col="predictor")
    assert len(tests) == 9  # the clear predictors only
    decay = pd.read_csv(out / "decay.csv").iloc[0]
    # Simulated means 0.8 % in sample, 0.6 % post-sample, 0.4 % post-publication.
    assert decay["beta_post_publication"] < decay["beta_post_sample"] < 0
    assert decay["n_predictors"] == 9
    scalars = record["scalars"]
    assert scalars["predictors"]["value"] == 9.0  # type: ignore[index]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "McLean-Pontiff decay (H2)" in html
    assert "CC BY 4.0" in html
    assert "not investment advice" in html

    broad = _config(
        tmp_path, paths, out="broad", replace={'["1_clear"]': '["1_clear", "2_likely"]'}
    )
    result = run_experiment(broad, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert result.record["scalars"]["predictors"]["value"] == 12.0
    assert result.record["scalars"]["configurations_tried"]["value"] == 2.0


def test_gaps_and_empty_universe_fail(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "gap", rng, gap=True)
    result = run_experiment(_config(tmp_path, paths, out="gap"), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    # P00 has 10 of 612 months missing (1.6 %): excluded and listed, not a failure.
    assert result.record["scalars"]["excluded_for_gaps"]["value"] == 1.0
    assert result.record["scalars"]["predictors"]["value"] == 8.0
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert "P00 (1.6%)" in html

    paths = _write_files(tmp_path / "data", rng)
    empty = _config(tmp_path, paths, out="empty", replace={'["1_clear"]': '["9_none"]'})
    result = run_experiment(empty, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "no predictors in categories" in str(result.record["error"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("significance = 0.05", "significance = 0", "significance must be in"),
        ("hlz_threshold = 3.0", "hlz_threshold = -1.0", "hlz_threshold must be positive"),
        ("min_months = 12", "min_months = 2", "min_months"),
        ('categories = ["1_clear"]', "categories = []", "non-empty list of names"),
    ],
)
def test_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    paths = {k: tmp_path / f"{k}.bin" for k in INPUTS}
    for path in paths.values():
        path.write_bytes(b"x")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, paths, replace={old: new}), kinds=KINDS)


def test_inconsistent_inputs_fail(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "extra", rng)
    doc = pd.read_csv(paths["signal_doc"])
    extra = doc.iloc[[0]].assign(Acronym="NotInReturns")
    pd.concat([doc, extra]).to_csv(paths["signal_doc"], index=False)
    result = run_experiment(_config(tmp_path, paths, out="extra"), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "no returns for predictors ['NotInReturns']" in str(result.record["error"])

    paths = _write_files(tmp_path / "holes", rng)
    wide = pd.read_parquet(paths["ls_returns"])
    wide.iloc[200:220, 1:] = np.nan  # 20 months inside every series
    wide.to_parquet(paths["ls_returns"], index=False)
    result = run_experiment(_config(tmp_path, paths, out="holes"), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "every selected predictor has too many missing months" in str(result.record["error"])


# --------------------------------------------------------------------------- second round (13.4b)
ROMANO_WOLF = "romano_wolf = { block_length = 6, n_resamples = 199 }\n"
TIME_EFFECTS = 'time_effects = ["trend", "month"]\n'
GROUPS = 'category_groups = ["Accounting", "Price", "Analyst"]\n'
_ROUND_ONE = {
    "in_sample_tests.csv",
    "in_sample_counts.csv",
    "post_publication_counts.csv",
    "by_predictor.csv",
    "decay.csv",
    "composites_later.csv",
    "composite_in_sample.csv",
}


def _tables(record: Mapping[str, Any]) -> set[str]:
    return {name for name in record["outputs"] if name.endswith(".csv")}


def test_without_the_new_parameters_nothing_changes(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    paths = _write_files(tmp_path / "data", rng)
    result = run_experiment(_config(tmp_path, paths), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert _tables(result.record) == _ROUND_ONE
    assert set(result.record["scalars"]) == {
        "configurations_tried",
        "predictors",
        "excluded_for_gaps",
        "decay_post_sample",
        "decay_post_publication",
        "p_post_publication",
        "composite_post_publication_mean",
    }
    counts = pd.read_csv(result.output_dir / "in_sample_counts.csv", index_col="rule")
    assert "Romano-Wolf" not in counts.index
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Second round" not in html


def test_romano_wolf_alone(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    config = _config(tmp_path, paths, extra=ROMANO_WOLF, seed=20261210)
    assert main(["run", str(config)]) == 0
    out = tmp_path / "results" / "run"
    record = _record(out)
    assert record["status"] == "success", record["error"]
    assert_labelled(record, out)
    outputs = record["outputs"]
    assert _tables(record) == _ROUND_ONE | {
        "romano_wolf_in_sample.csv",
        "romano_wolf_post_publication.csv",
    }
    assert outputs["romano_wolf_in_sample.csv"]["tag"] == "in_sample"  # type: ignore[index]
    assert outputs["romano_wolf_post_publication.csv"]["tag"] == "out_of_sample"  # type: ignore[index]
    tests = pd.read_csv(out / "romano_wolf_in_sample.csv", index_col="predictor")
    assert len(tests) == 9
    counts = pd.read_csv(out / "in_sample_counts.csv", index_col="rule")
    assert counts.loc["Romano-Wolf", "significant"] == int(tests["rejected"].sum())
    assert counts.loc["Romano-Wolf", "tested"] == 9
    later = pd.read_csv(out / "post_publication_counts.csv", index_col="rule")
    assert "Romano-Wolf" in later.index
    scalars = record["scalars"]
    assert scalars["romano_wolf_thin_draws"]["tag"] == "descriptive"  # type: ignore[index]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Second round" in html
    assert "block length 6" in html


def test_romano_wolf_is_reproducible_with_its_seed(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    paths = _write_files(tmp_path / "data", rng)
    first = run_experiment(
        _config(tmp_path, paths, out="a", extra=ROMANO_WOLF, seed=7), kinds=KINDS, overwrite=False
    )
    second = run_experiment(
        _config(tmp_path, paths, out="b", extra=ROMANO_WOLF, seed=7), kinds=KINDS, overwrite=False
    )
    assert first.succeeded
    assert second.succeeded
    for name in ("romano_wolf_in_sample.csv", "romano_wolf_post_publication.csv"):
        assert (first.output_dir / name).read_bytes() == (second.output_dir / name).read_bytes()


def test_the_seed_follows_romano_wolf(tmp_path: Path) -> None:
    paths = {k: tmp_path / f"{k}.bin" for k in INPUTS}
    for path in paths.values():
        path.write_bytes(b"x")
    with pytest.raises(ValidationError, match="seed is required"):
        validate_experiment(_config(tmp_path, paths, extra=ROMANO_WOLF), kinds=KINDS)
    with pytest.raises(ValidationError, match="remove \\[experiment\\] seed"):
        validate_experiment(_config(tmp_path, paths, extra=TIME_EFFECTS, seed=1), kinds=KINDS)
    assert KINDS["study_factor_zoo"].seed_words == "required with romano_wolf, refused otherwise"


def test_time_effects_alone(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    result = run_experiment(
        _config(tmp_path, paths, extra=TIME_EFFECTS), kinds=KINDS, overwrite=False
    )
    assert result.succeeded, result.record["error"]
    assert_labelled(result.record, result.output_dir)
    assert _tables(result.record) == _ROUND_ONE | {"decay_time_effects.csv"}
    assert result.record["outputs"]["decay_time_effects.csv"]["tag"] == "out_of_sample"
    frame = pd.read_csv(result.output_dir / "decay_time_effects.csv", index_col="specification")
    assert list(frame.index) == ["predictor effects", "trend", "month effects"]
    base = pd.read_csv(result.output_dir / "decay.csv").iloc[0]
    assert frame.loc["predictor effects", "beta_post_publication"] == pytest.approx(
        base["beta_post_publication"]
    )
    assert np.isnan(float(frame["trend"]["month effects"]))
    assert np.isfinite(float(frame["trend"]["trend"]))
    scalars = result.record["scalars"]
    for name in ("H5_trend_supported", "H5_month_supported"):
        assert scalars[name]["tag"] == "out_of_sample"
        assert scalars[name]["value"] in (0.0, 1.0)
    beta = float(frame["beta_post_publication"]["trend"])
    pvalue = float(frame["p_post_publication"]["trend"])
    expected = float(beta < 0 and pvalue <= 0.05)
    assert scalars["H5_trend_supported"]["value"] == expected
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Calendar time (H5)" in html


def test_category_groups_alone(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    result = run_experiment(_config(tmp_path, paths, extra=GROUPS), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert_labelled(result.record, result.output_dir)
    assert _tables(result.record) == _ROUND_ONE | {"decay_by_category.csv"}
    assert result.record["outputs"]["decay_by_category.csv"]["tag"] == "out_of_sample"
    frame = pd.read_csv(result.output_dir / "decay_by_category.csv", index_col="group")
    # Clear predictors P00-P08 by i % 4: Accounting 3, Price 2, Analyst 2, Trading 2 (Other).
    assert list(frame.index) == ["Accounting", "Price", "Analyst", "Other"]
    assert frame["predictors"].tolist() == [3, 2, 2, 2]
    scalars = result.record["scalars"]
    assert scalars["category_wald_f"]["tag"] == "out_of_sample"
    assert 0.0 <= scalars["category_wald_p"]["value"] <= 1.0
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Decay by data category (H6)" in html
    assert "3 restrictions" in html

    unknown = 'category_groups = ["Accounting", "Options"]\n'
    result = run_experiment(
        _config(tmp_path, paths, out="unknown", extra=unknown), kinds=KINDS, overwrite=False
    )
    assert not result.succeeded
    assert "'Options' is not a Cat.Data value" in str(result.record["error"])


def test_all_three_together(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    extra = ROMANO_WOLF + TIME_EFFECTS + GROUPS
    result = run_experiment(
        _config(tmp_path, paths, extra=extra, seed=3), kinds=KINDS, overwrite=False
    )
    assert result.succeeded, result.record["error"]
    assert_labelled(result.record, result.output_dir)
    assert _tables(result.record) == _ROUND_ONE | {
        "romano_wolf_in_sample.csv",
        "romano_wolf_post_publication.csv",
        "decay_time_effects.csv",
        "decay_by_category.csv",
    }


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("romano_wolf = { block_length = 0, n_resamples = 199 }\n", "block_length"),
        ("romano_wolf = { block_length = 6, n_resamples = 50 }\n", "n_resamples"),
        ("romano_wolf = { block_length = 6 }\n", "n_resamples"),
        ('time_effects = ["year"]\n', "time_effects"),
        ('time_effects = ["trend", "trend"]\n', "duplicates"),
        ("time_effects = []\n", "non-empty"),
        ('category_groups = ["Accounting", "Other"]\n', "Other"),
        ("category_groups = []\n", "non-empty"),
    ],
)
def test_new_parameters_are_validated(tmp_path: Path, extra: str, message: str) -> None:
    paths = {k: tmp_path / f"{k}.bin" for k in INPUTS}
    for path in paths.values():
        path.write_bytes(b"x")
    seed = 1 if extra.startswith("romano_wolf") else None
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, paths, extra=extra, seed=seed), kinds=KINDS)


@pytest.mark.parametrize(("effect", "row"), [("trend", "trend"), ("month", "month effects")])
def test_one_time_effect_at_a_time(
    tmp_path: Path, rng: np.random.Generator, effect: str, row: str
) -> None:
    paths = _write_files(tmp_path / "data", rng)
    extra = f'time_effects = ["{effect}"]\n'
    result = run_experiment(_config(tmp_path, paths, extra=extra), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    frame = pd.read_csv(result.output_dir / "decay_time_effects.csv", index_col="specification")
    assert list(frame.index) == ["predictor effects", row]
    supported = {name for name in result.record["scalars"] if name.startswith("H5_")}
    assert supported == {f"H5_{effect}_supported"}


def test_a_predictor_without_a_category_is_refused(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    paths = _write_files(tmp_path / "data", rng)
    doc = pd.read_csv(paths["signal_doc"])
    doc.loc[doc["Acronym"] == "P03", "Cat.Data"] = np.nan
    doc.to_csv(paths["signal_doc"], index=False)
    result = run_experiment(_config(tmp_path, paths, extra=GROUPS), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "predictors without a Cat.Data value: ['P03']" in str(result.record["error"])
