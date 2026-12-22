"""Kind ``model_check_panel`` and the setting ``estimation_uncertainty`` end to end (22.14)."""

from __future__ import annotations

import itertools
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS, _blocks

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
P = "example_model_check_panel.toml"


def _localise(name: str, tmp: Path, *changes: tuple[str, str]) -> Path:
    text = (CONFIGS / name).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    directory = tomllib.loads(text)["output"]["directory"]
    text = text.replace(f'"{directory}"', f'"{(tmp / "out").as_posix()}"')
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new, 1)
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def _run(name: str, tmp: Path, *changes: tuple[str, str]) -> Path:
    result = run_experiment(_localise(name, tmp, *changes), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return tmp / "out"


@pytest.fixture(scope="module")
def panel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _run(P, tmp_path_factory.mktemp("panel"))


def test_the_dates_and_the_test_follow_from_the_origins(panel: Path) -> None:
    origins = pd.read_csv(panel / "origins.csv")
    last = (origins["origin"] + origins["horizon_years"]).max()
    five = origins[origins["horizon_years"] == 5]
    assert (five["window_last"] == five["origin"] - 1).all()  # one year of embargo
    assert (five["window_first"] == five["origin"] - 10).all()
    free = five[five["independent"]]
    dates = sorted(free["origin"].unique())
    assert dates[-1] == last - 5
    assert set(np.diff(dates)) == {5}
    # d(t) by hand: the mean over the countries of the score with minus the score without.
    score = free.pivot_table(
        index=["origin", "country"], columns="method", values="interval_score_90"
    )
    d = (score["blocks_uncertain"] - score["blocks"]).groupby(level="origin").mean()
    table = pd.read_csv(panel / "dates.csv")
    table = table[table["horizon_years"] == 5]
    assert table["score_difference"].to_numpy() == pytest.approx(d.to_numpy())
    test = pd.read_csv(panel / "test.csv").iloc[0]
    signs = itertools.product((1, -1), repeat=len(d))
    sums = [float(np.dot(np.abs(d), s)) for s in signs]
    assert test["p_value"] == pytest.approx(np.mean([x <= d.sum() + 1e-12 for x in sums]))
    assert test["observed"] == pytest.approx(
        five[five["method"] == "blocks_uncertain"]["inside_90"].mean()
    )


def test_an_outcome_by_hand_and_the_same_outcomes_for_both_methods(panel: Path) -> None:
    origins = pd.read_csv(panel / "origins.csv")
    wide = origins.pivot_table(
        index=["country", "horizon_years", "origin"], columns="method", values="realised"
    )
    assert np.array_equal(wide["blocks"], wide["blocks_uncertain"])
    italy = wide["blocks"].loc["ITA"]
    first = int(italy.loc[5].index[0])
    parts = [italy.loc[(1, first + k)] for k in range(5)]
    assert italy.loc[(5, first)] == pytest.approx(math.fsum(parts))


def test_coverage_is_the_share_of_the_origins(panel: Path) -> None:
    origins = pd.read_csv(panel / "origins.csv")
    coverage = pd.read_csv(panel / "coverage.csv")
    row = coverage[
        (coverage["country"] == "USA")
        & (coverage["method"] == "blocks")
        & (coverage["horizon_years"] == 5)
        & (coverage["band"] == 50)
    ].iloc[0]
    part = origins[(origins["country"] == "USA") & (origins["method"] == "blocks")
                   & (origins["horizon_years"] == 5)]  # fmt: skip
    assert row["origins"] == len(part)
    assert row["observed"] == pytest.approx(part["inside_50"].mean())
    assert row["mean_interval_score"] == pytest.approx(part["interval_score_50"].mean())


def test_a_gap_makes_two_stretches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A year missing in the middle: no window, origin or horizon touches it."""
    real = _blocks.run_data

    def with_a_gap(*args: object, **options: object) -> object:
        data = real(*args, **options)  # type: ignore[arg-type]
        for dataset in data.datasets.values():
            dataset.data.loc["1925-12-31", "ITA.eq_tr"] = np.nan
        return data

    monkeypatch.setattr(_blocks, "run_data", with_a_gap)
    out = _run(P, tmp_path, ('countries = ["ita", "usa"]', 'countries = ["ita"]'),
               ("paths = 500", "paths = 100"))  # fmt: skip
    origins = pd.read_csv(out / "origins.csv")
    touched = (origins["window_first"] <= 1925) & (
        origins["origin"] + origins["horizon_years"] >= 1925
    )
    assert not touched.any()
    assert (origins["window_first"] > 1925).any()
    assert (origins["window_first"] < 1925).any()


def test_nominal_outcomes(tmp_path: Path, panel: Path) -> None:
    out = _run(P, tmp_path, ("real = true", "real = false"), ("paths = 500", "paths = 100"))
    keys = ["country", "method", "horizon_years", "origin"]
    nominal, real = (pd.read_csv(x / "origins.csv").set_index(keys) for x in (out, panel))
    # The first year has no inflation (no index before it), so real terms start a year later.
    both = nominal["realised"].align(real["realised"], join="inner")
    assert len(both[0]) == len(real) < len(nominal)
    assert not np.allclose(*both)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('["ita", "usa"]', '["ita", "ita"]', "countries must be a list of distinct"),
        ('["ita", "usa"]', '["atl"]', "unknown countries"),
        ("equity = 0.6", "stocks = 0.6", "unknown weights"),
        ("equity = 0.6", "equity = 0.5", "add up to 1"),
        ("[parameters.weights]\nequity = 0.6\nbonds = 0.4", "", "weights"),
        ('mean_block_length = 3', "mean_block_length = 11", "longer than the window"),
        ('method = "bootstrap"\nmean_block_length = 3', 'method = "copula"\nfamily = "t"',
         "a panel compares"),
        ("horizons_years = [1, 5]", "horizons_years = [0, 5]", "whole years >= 1"),
        ("bands = [50, 90]", "bands = [90, 100]", "between 0 and 100"),
        ('against = "blocks"', 'against = "blocks_uncertain"', "two different methods"),
        ("horizon_years = 5", "horizon_years = 3", "a horizon and a band of the run"),
        ("band = 90", "band = 80", "a horizon and a band of the run"),
    ],
)  # fmt: skip
def test_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(P, tmp_path, (old, new)), kinds=KINDS)


@pytest.mark.parametrize(
    ("window", "horizon", "message"),
    [(60, 5, "no country has a window"), (24, 25, "at least two dates")],
)
def test_too_few_years(tmp_path: Path, window: int, horizon: int, message: str) -> None:
    changes = (
        ("window_years = 10", f"window_years = {window}"),
        ("horizons_years = [1, 5]", f"horizons_years = [{horizon}]"),
        ("horizon_years = 5", f"horizon_years = {horizon}"),
        ("paths = 500", "paths = 100"),
    )
    result = run_experiment(_localise(P, tmp_path, *changes), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert message in str(result.record["error"])


BLOCKS = "mean_block_length = 3"
NORMAL = 'engine = "normal"'
SETTING = "\nestimation_uncertainty = "


def test_the_check_takes_the_setting_and_false_changes_nothing(tmp_path: Path) -> None:
    name = "example_model_check_jst.toml"
    for folder in ("plain", "off", "on"):
        (tmp_path / folder).mkdir()
    plain = _run(name, tmp_path / "plain")
    off = _run(name, tmp_path / "off", (BLOCKS, BLOCKS + SETTING + "false"),
               (NORMAL, NORMAL + SETTING + "false"))  # fmt: skip
    on = _run(name, tmp_path / "on", (BLOCKS, BLOCKS + SETTING + "true"),
              (NORMAL, NORMAL + SETTING + "true"))  # fmt: skip
    for table in ("origins", "coverage", "pit", "scores"):
        assert (plain / f"{table}.csv").read_bytes() == (off / f"{table}.csv").read_bytes()
    a, b = (pd.read_csv(x / "scores.csv") for x in (plain, on))
    assert not np.allclose(a["mean_interval_score_90"], b["mean_interval_score_90"])
    origins = pd.read_csv(plain / "origins.csv")
    first = origins[(origins["method"] == "normal") & (origins["horizon_years"] == 1)]
    assert a.loc[0, "mean_interval_score_90"] == pytest.approx(first["interval_score_90"].mean())


@pytest.mark.parametrize(
    "name", ["example_future_lab_regimes.toml", "example_model_check_regimes.toml"]
)
def test_methods_without_a_rule_refuse_the_setting(tmp_path: Path, name: str) -> None:
    old = 'method = "regimes"'
    path = _localise(name, tmp_path, (old, old + SETTING + "true"))
    with pytest.raises(ValidationError, match="regimes has no rule for the error"):
        validate_experiment(path, kinds=KINDS)


def _future(tmp: Path, value: str) -> Path:
    text = (CONFIGS / "example_future_lab.toml").read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("window_end"))
    tmp.mkdir()
    return _run("example_future_lab.toml", tmp, (line, line + SETTING + value))


def test_the_projection_takes_the_setting(tmp_path: Path) -> None:
    off, on = _future(tmp_path / "off", "false"), _future(tmp_path / "on", "true")
    said = "Each path draws its own estimate of the window first"
    assert said in (on / "NOTICE.txt").read_text(encoding="utf-8")
    assert said not in (off / "NOTICE.txt").read_text(encoding="utf-8")
    source = pd.read_csv(on / "assumptions.csv")["source"]
    assert source.str.endswith(", with its estimation error").all()
    a, b = (pd.read_csv(x / "fan_real.csv").iloc[-1] for x in (off, on))
    name = next(c for c in a.index if str(c).endswith("_p50"))[:-4]
    ends = [c for c in a.index if str(c).startswith(f"{name}_p")]
    low, high = ends[0], ends[-1]
    assert math.log(b[high] / b[low]) > math.log(a[high] / a[low])
