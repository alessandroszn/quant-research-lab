"""Kind ``future_lab`` end to end on the examples (design note 14.3a)."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"


def _localise(name: str, tmp: Path, **replace: str) -> Path:
    """Copy an example config into ``tmp`` with absolute inputs and a temporary output."""
    text = (CONFIGS / name).read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    raw = tomllib.loads(text)
    out = (tmp / name.removesuffix(".toml")).as_posix()
    text = text.replace(f'directory = "{raw["output"]["directory"]}"', f'directory = "{out}"')
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"local-{name}"
    path.write_text(text, encoding="utf-8")
    return path


def _out(tmp: Path, name: str) -> Path:
    return tmp / name.removesuffix(".toml")


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_estimated_assumptions_and_three_candidates(tmp_path: Path) -> None:
    name = "example_future_lab.toml"
    result = run_experiment(_localise(name, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, name)
    record = _record(out)
    for table in ("assumptions", "correlation", "fan_real", "candidates", "paired"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "in_sample"  # type: ignore[index]
    assumptions = pd.read_csv(out / "assumptions.csv", index_col=0)
    assert list(assumptions.index) == ["developed_equity", "euro_gov_10y", "euro_cash", "inflation"]
    eq = assumptions.loc["developed_equity"]
    assert eq["periods"] == 84
    assert eq["standard_error_of_mean"] == pytest.approx(
        eq["annual_volatility"] / math.sqrt(84 / 12)
    )
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    assert list(candidates.index) == ["balanced", "growth", "cautious"]
    for column in ("p_goal", "p_depleted"):
        p, se = candidates[column], candidates[f"{column}_se"]
        assert ((se - (p * (1 - p) / 2000) ** 0.5).abs() < 1e-12).all()
    paired = pd.read_csv(out / "paired.csv", index_col=0)
    assert list(paired.index) == ["growth", "cautious"]
    assert (paired["reference"] == "balanced").all()
    fan = pd.read_csv(out / "fan_real.csv", index_col=0)
    assert len(fan) == 20 * 12 + 1
    assert fan.iloc[0].tolist() == [50000.0] * fan.shape[1]
    scalars = {k: v["value"] for k, v in record["scalars"].items()}  # type: ignore[attr-defined]
    assert scalars["method"] == "estimated"
    assert scalars["balanced_p_goal"] == pytest.approx(candidates.loc["balanced", "p_goal"])
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "drawn as student-t log returns" in notice
    assert "same simulated paths" in notice
    assert "not a forecast" in notice


def test_typed_assumptions_match_the_projection_kind(tmp_path: Path) -> None:
    """One candidate under typed assumptions equals the projection kind on the same numbers."""
    name = "example_future_lab_typed.toml"
    config = _localise(
        name, tmp_path,
        **{"[parameters.candidates.growth]\ndeveloped_equity = 0.8\neuro_gov_10y = 0.2\n": ""},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, name)
    record = _record(out)
    assert record["outputs"]["candidates.csv"]["tag"] == "descriptive"  # type: ignore[index]
    assert not (out / "paired.csv").exists()  # one candidate: nothing to pair
    assumptions = pd.read_csv(out / "assumptions.csv", index_col=0)
    assert assumptions.loc["inflation", "annual_mean_log_return"] == 0.02
    projection = tmp_path / "projection.toml"
    projection.write_text(
        f"""[experiment]
name = "check"
kind = "projection"
hypothesis = "descriptive"
seed = 20261118

[inputs]

[parameters]
engine = {{ name = "normal" }}
paths = 2000
periods = 180
start = 2026-12-31
goal_real = 100000
percentiles = [5, 50, 95]
early_periods = 60
sensitivity = false
correlation = [[1.0, 0.1], [0.1, 1.0]]
flows = []

[parameters.assets]
developed_equity = {{ mean = {0.05 / 12!r}, volatility = {0.16 / math.sqrt(12)!r}, weight = 0.6 }}
euro_gov_10y = {{ mean = {0.02 / 12!r}, volatility = {0.07 / math.sqrt(12)!r}, weight = 0.4 }}

[parameters.plan]
initial_wealth = 50000
currency = "EUR"
periods_per_year = 12
flow_timing = "start"
rebalance_every = 12
annual_cost = 0.002
inflation = 0.02
capital_gains_tax = 0.26
wealth_tax = 0.0

[output]
directory = "{(tmp_path / "projection").as_posix()}"
""",
        encoding="utf-8",
    )
    check = run_experiment(projection, kinds=KINDS, overwrite=False)
    assert check.succeeded, check.record["error"]
    terminal = pd.read_csv(tmp_path / "projection" / "terminal.csv", index_col=0)
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    columns = ["real_p5", "real_p50", "real_p95"]
    ours = candidates.loc["balanced", columns].to_numpy(dtype=float).tolist()
    assert ours == pytest.approx(terminal["real"].tolist(), rel=1e-12)


def test_bootstrap_of_the_annual_jst_history(tmp_path: Path) -> None:
    name = "example_future_lab_bootstrap.toml"
    result = run_experiment(_localise(name, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, name)
    assumptions = pd.read_csv(out / "assumptions.csv", index_col=0)
    assert assumptions.loc["jst_equity_ita", "periods"] == 50
    assert "resampled from 1901-12 to 1950-12" in str(assumptions.loc["jst_equity_ita", "source"])
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    assert (candidates["p_depleted"] > 0).all()  # withdrawals of 4 % a year, indexed, taxed
    fan = pd.read_csv(out / "fan_real.csv", index_col=0)
    assert len(fan) == 31  # 30 years and the start
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "nothing worse than the window can happen" in notice


T = "example_future_lab_typed.toml"
E = "example_future_lab.toml"


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        (T, "euro_gov_10y = 0.2\n", "euro_gov_10y = 0.1\n", "candidate growth: .*add up to 1"),
        (T, "euro_gov_10y = 0.2\n", "euro_gov_10y = 0.1\ngold = 0.1\n", "not chosen"),
        (T, 'engine = "normal"', 'engine = "normal"\ndof = 5', "dof goes only"),
        (T, 'engine = "normal"', 'engine = "student_t"', "needs dof"),
        (T, 'engine = "normal"', 'engine = "student_t"\ndof = 2', "dof"),
        (T, "correlation = [[1.0, 0.1], [0.1, 1.0]]", "correlation = [[1.0]]", "2 x 2 matrix"),
        (T, "means = { developed_equity = 0.05, euro_gov_10y = 0.02 }",
         "means = { developed_equity = 0.05 }", "one number per block"),
        (T, "inflation = 0.02", "inflation = 1.5", "between -100 % and 100 %"),
        (T, 'method = "typed"', 'method = "guess"', "method must be one of"),
        (E, "dof = 5", "dof = 5\nmean_block_length = 3", "unknown"),
        (E, "window_end = 2021-12-31", "window_end = 2014-12-31", "window_start must not be"),
    ],
)  # fmt: skip
def test_parameters_are_validated(
    tmp_path: Path, name: str, old: str, new: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(name, tmp_path, **{old: new}), kinds=KINDS)


def test_more_refusals(tmp_path: Path) -> None:
    many = "".join(f"\n[parameters.candidates.c{i}]\ndeveloped_equity = 1.0\n" for i in range(6))
    with pytest.raises(ValidationError, match="at most 6 candidates"):
        validate_experiment(
            _localise(T, tmp_path / "many", **{"[parameters.assumptions]": many
                                                 + "\n[parameters.assumptions]"}),
            kinds=KINDS,
        )  # fmt: skip
    block = _localise(
        E, tmp_path / "block",
        **{'engine = "student_t"\ndof = 5': "mean_block_length = 0.5",
           'method = "estimated"': 'method = "bootstrap"'},
    )  # fmt: skip
    with pytest.raises(ValidationError, match="at least 1 period"):
        validate_experiment(block, kinds=KINDS)
    no_dof = _localise(
        E, tmp_path / "nodof",
        **{'engine = "student_t"\n': "mean_block_length = 3\n",
           'method = "estimated"': 'method = "bootstrap"'},
    )  # fmt: skip
    with pytest.raises(ValidationError, match="the bootstrap takes no dof"):
        validate_experiment(no_dof, kinds=KINDS)
    for old, new, message in (
        ("percentiles = [5, 25, 50, 75, 95]", "percentiles = 5", "percentiles must be a list"),
        ('currency = "EUR"', 'currency = "native"', "real terms|one currency"),
    ):  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            validate_experiment(_localise(E, tmp_path / "x", **{old: new}), kinds=KINDS)
    # A key given as a value instead of a table: the table is removed, the value set.
    assumptions = (
        '[parameters.assumptions]\nmethod = "typed"\n'
        "means = { developed_equity = 0.05, euro_gov_10y = 0.02 }\n"
        "volatilities = { developed_equity = 0.16, euro_gov_10y = 0.07 }\n"
        "correlation = [[1.0, 0.1], [0.1, 1.0]]\n"
        'engine = "normal"\ninflation = 0.02\n'
    )
    candidates = (
        "[parameters.candidates.balanced]\ndeveloped_equity = 0.6\neuro_gov_10y = 0.4\n\n"
        "[parameters.candidates.growth]\ndeveloped_equity = 0.8\neuro_gov_10y = 0.2\n"
    )
    for table_, value, message in (
        (assumptions, "assumptions = 1", "assumptions must be a table"),
        (candidates, "candidates = 1", "candidates must be a table"),
        (candidates, "candidates = { a = 1 }", "candidate a: weights must be a table"),
        ("native", "native", "one currency"),
    ):
        changes = {table_: "", "early_periods = 60": f"early_periods = 60\n{value}"}
        if table_ == "native":
            changes = {
                'blocks = ["developed_equity", "euro_gov_10y"]':
                    'blocks = ["us_equity", "euro_gov_10y"]',
                'currency = "EUR"': 'currency = "native"',
                "developed_equity": "us_equity",
            }  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            validate_experiment(_localise(T, tmp_path / "t", **changes), kinds=KINDS)
    nohicp = _localise(E, tmp_path / "nohicp", **{'hicp = "': 'unused_hicp = "'})
    with pytest.raises(ValidationError, match=r"need \['hicp'\]|unknown"):
        validate_experiment(nohicp, kinds=KINDS)
    countries = _localise(
        "example_future_lab_bootstrap.toml", tmp_path / "two",
        **{'blocks = ["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita"]':
           'blocks = ["jst_equity_ita", "jst_bonds_usa"]'},
    )  # fmt: skip
    with pytest.raises(ValidationError, match="one country's blocks"):
        validate_experiment(countries, kinds=KINDS)


def test_run_time_refusals(tmp_path: Path) -> None:
    early = _localise(T, tmp_path / "early", **{"early_periods = 60": "early_periods = 999"})
    result = run_experiment(early, kinds=KINDS, overwrite=False)
    assert "early_periods (999) is longer than the horizon (180)" in str(result.record["error"])
    long_blocks = _localise(
        "example_future_lab_bootstrap.toml", tmp_path / "blocks",
        **{"mean_block_length = 5": "mean_block_length = 60"},
    )  # fmt: skip
    result = run_experiment(long_blocks, kinds=KINDS, overwrite=False)
    assert "longer than the window (50 periods)" in str(result.record["error"])


def test_a_band_and_the_sensitivity_table(tmp_path: Path) -> None:
    config = _localise(
        T, tmp_path,
        **{"rebalance_every = 12": "rebalance_every = 0\nrebalance_band = 0.05\nband_to = \"band\"",
           "early_periods = 60": "early_periods = 60\nsensitivity = true"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, T)
    table = pd.read_csv(out / "sensitivity.csv")
    assert len(table) == 5 * 2
    assert table["applicable"].all()
    median, goal = _by(table, "median_real"), _by(table, "p_goal")
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    assert goal["balanced", "base"] == pytest.approx(candidates["p_goal"].to_numpy(dtype=float)[0])
    assert median["balanced", "base"] == pytest.approx(
        candidates["real_p50"].to_numpy(dtype=float)[0]
    )
    for change in ("mean_down", "inflation_up", "cost_up"):
        assert median["growth", change] < median["growth", "base"]
    bootstrap = _localise(
        "example_future_lab_bootstrap.toml", tmp_path / "boot",
        **{"early_periods = 10": "early_periods = 10\nsensitivity = true"},
    )  # fmt: skip
    result = run_experiment(bootstrap, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(
        _out(tmp_path / "boot", "example_future_lab_bootstrap.toml") / "sensitivity.csv"
    )
    vol = table[table["change"] == "vol_up"]
    assert not vol["applicable"].any()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("rebalance_every = 12", "rebalance_every = 12\nrebalance_band = 0.05",
         "rebalance_every = 0 with a band"),
        ("rebalance_every = 12", "rebalance_every = 12\nband_to = \"band\"",
         "band_to goes with rebalance_band"),
        ("rebalance_every = 12", "rebalance_every = 0\nrebalance_band = 1.0", "rebalance_band"),
        ("early_periods = 60", "early_periods = 60\nsensitivity = 1", "sensitivity"),
    ],
)  # fmt: skip
def test_band_and_sensitivity_parameters(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(T, tmp_path, **{old: new}), kinds=KINDS)


def _by(table: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    """Map (candidate, change) to a column's value, as floats."""
    values = table[column].to_numpy(dtype=float)
    return {
        (str(c), str(k)): float(v)
        for c, k, v in zip(table["candidate"], table["change"], values, strict=True)
    }


# ------------------------------------------------------------------------------ copula (16.3b)
C = "example_future_lab_copula.toml"


def test_the_copula_method(tmp_path: Path) -> None:
    result = run_experiment(_localise(C, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, C)
    record = _record(out)
    for table in ("assumptions", "correlation", "copula_fit", "copula_tail", "candidates"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "in_sample"  # type: ignore[index]
    # The same window as the estimated example: the same stated moments, another source.
    estimated = run_experiment(_localise("example_future_lab.toml", tmp_path), kinds=KINDS,
                               overwrite=False)  # fmt: skip
    assert estimated.succeeded, estimated.record["error"]
    mine = pd.read_csv(out / "assumptions.csv", index_col=0)
    theirs = pd.read_csv(_out(tmp_path, "example_future_lab.toml") / "assumptions.csv", index_col=0)
    numbers = ["annual_mean_log_return", "annual_volatility", "standard_error_of_mean", "periods"]
    pd.testing.assert_frame_equal(mine[numbers], theirs[numbers])
    assert mine["source"].iloc[0] == (
        "the window's own values from 2015-01 to 2021-12, tied by a t copula"
    )
    fit = pd.read_csv(out / "copula_fit.csv", index_col="family")
    assert list(fit.index) == ["t"]
    assert fit.loc["t", "observations"] == 84
    assert fit.loc["t", "parameters"] == 7  # six correlations among four series, and nu
    assert "hard to pin down below about 250" in str(fit.loc["t", "note"])
    tail = pd.read_csv(out / "copula_tail.csv", index_col="pair")
    assert len(tail) == 6
    assert "developed_equity / inflation" in tail.index
    assert list(tail.columns) == ["kendall_tau", "rho", "tail_dependence"]
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "tied together by a t copula fitted to their ranks" in notice
    assert "no volatility clustering" in notice
    assert record["scalars"]["method"]["value"] == "copula"  # type: ignore[index]


def test_the_copula_method_s_sensitivity_and_gaussian_family(tmp_path: Path) -> None:
    config = _localise(
        C, tmp_path, **{'family = "t"': 'family = "gaussian"', "paths = 2000": "paths = 300",
                        'goal_real = 200000': 'goal_real = 200000\nsensitivity = true'},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, C)
    table = pd.read_csv(out / "sensitivity.csv")
    assert table["applicable"].all()  # the copula has a mean to stretch around
    fit = pd.read_csv(out / "copula_fit.csv", index_col="family")
    assert fit.loc["gaussian", "parameters"] == 6
    tail = pd.read_csv(out / "copula_tail.csv", index_col="pair")
    assert (tail["tail_dependence"] == 0).all()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('family = "t"', 'family = "gumbel"', "family"),
        ('family = "t"', 'family = "t"\ndof = 5', "unknown keys"),
        ('family = "t"\n', "", "missing"),
        ("window_start = 2015-01-01", "window_start = 2022-01-01", "must not be after"),
    ],
)
def test_copula_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(C, tmp_path, **{old: new}), kinds=KINDS)


def test_copula_run_time_refusals(tmp_path: Path) -> None:
    short = _localise(
        C, tmp_path / "short", **{"window_start = 2015-01-01": "window_start = 2020-01-01"}
    )
    result = run_experiment(short, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "24 periods; the copula method needs at least 60" in str(result.record["error"])
    clayton = _localise(C, tmp_path / "clayton", **{'family = "t"': 'family = "clayton"'})
    result = run_experiment(clayton, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "negative Kendall's tau" in str(result.record["error"])


def test_the_copula_pairs_of_a_clayton_fit() -> None:
    # Clayton has one theta and no correlation matrix: the table has no rho column.
    from qrlab.experiments.kinds.future_lab import _copula_pairs
    from qrlab.risk.copula import CopulaFit, clayton_tail_dependence, clayton_tau

    fit = CopulaFit(
        family="clayton", assets=("a", "b", "c"), correlation=None, nu=None, theta=2.0,
        std_errors={"theta": 0.1}, loglik=0.0, parameters=1, n=100,
    )  # fmt: skip
    table = _copula_pairs(fit)
    assert list(table.index) == ["a / b", "a / c", "b / c"]
    assert list(table.columns) == ["kendall_tau", "tail_dependence"]
    assert (table["kendall_tau"] == clayton_tau(2.0)).all()
    assert (table["tail_dependence"] == clayton_tail_dependence(2.0)).all()


# ------------------------------------------------------------------------------ regimes (16.4b)
R = "example_future_lab_regimes.toml"


def test_the_regime_method(tmp_path: Path) -> None:
    import make_example_regime_blocks as regime_data

    result = run_experiment(_localise(R, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = _out(tmp_path, R)
    record = _record(out)
    for table in ("regime_fit", "regime_transition", "regime_probabilities", "candidates"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "in_sample"  # type: ignore[index]
    fit = pd.read_csv(out / "regime_fit.csv", index_col="regime")
    assert list(fit.index) == ["regime 1", "regime 2"]
    assert "mean_annual" not in fit.columns  # no single portfolio in the future lab
    assert "duration_periods" in fit.columns
    moments = pd.read_csv(out / "regime_moments.csv")
    assert set(moments["series"]) == {"developed_equity", "german_gov_10y", "inflation"}
    # Against the truth: the window's smoothed probabilities follow the regimes the data were
    # drawn from (measured: 91.6 % of months right).
    probabilities = pd.read_csv(out / "regime_probabilities.csv", index_col="date",
                                parse_dates=True)  # fmt: skip
    assert len(probabilities) == 275
    truth = regime_data.states().reindex(probabilities.index).to_numpy()
    guessed = (probabilities["smoothed regime 2"] > 0.5).to_numpy().astype(int)
    assert (guessed == truth).mean() > 0.85
    transition = pd.read_csv(out / "regime_transition.csv")
    stay = transition[transition["from"] == transition["to"]]["probability"].to_numpy()
    assert stay == pytest.approx([0.97, 0.90], abs=0.04)  # the true chain
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "A 2-regime Markov-switching model fitted to the stated window" in notice
    assert "bad months come in runs" in notice
    assert record["scalars"]["method"]["value"] == "regimes"  # type: ignore[index]


def test_the_regime_method_s_sensitivity(tmp_path: Path) -> None:
    config = _localise(
        R, tmp_path, **{"paths = 2000": "paths = 200",
                        "goal_real = 200000": "goal_real = 200000\nsensitivity = true"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(_out(tmp_path, R) / "sensitivity.csv")
    vol = table[table["change"] == "vol_up"]
    assert not vol["applicable"].any()  # no single mean to stretch around
    assert table[table["change"] == "mean_down"]["applicable"].all()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("regimes = 2", "regimes = 4", "2 or 3"),
        ("starts = 5", "starts = -1", "starts"),
        ("starts = 5\n", "", "missing"),
        ("starts = 5", 'starts = 5\nengine = "normal"', "unknown keys"),
        ("window_start = 1999-02-01", "window_start = 2022-02-01", "must not be after"),
    ],
)
def test_regime_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(R, tmp_path, **{old: new}), kinds=KINDS)


def test_a_short_window_for_the_regimes_is_refused(tmp_path: Path) -> None:
    short = _localise(R, tmp_path, **{"window_start = 1999-02-01": "window_start = 2015-01-01"})
    result = run_experiment(short, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "84 periods; 2 regimes on 3 series have 20 parameters" in str(result.record["error"])
