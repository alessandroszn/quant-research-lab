"""Kind ``construction_lab`` end to end on its example, and its refusals (design note 14.5b)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from frame_helpers import number
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
NAME = "example_construction_lab.toml"
METHODS = (
    'methods = ["minimum_variance", "risk_parity", "maximum_diversification", "hrp",\n'
    '           "maximum_sharpe", "frontier"]'
)

GROUP = (
    "[parameters.constraints.groups]\n"
    'core = { blocks = ["us_equity", "developed_equity"], range = [0.1, 0.7] }\n\n'
)
BOUNDS_TABLE = "[parameters.constraints.bounds]"


def _localise(tmp: Path, **replace: str) -> Path:
    """Copy the example into ``tmp`` with absolute inputs, a temporary output and changes."""
    text = (CONFIGS / NAME).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    raw = tomllib.loads(text)
    text = text.replace(
        f'directory = "{raw["output"]["directory"]}"', f'directory = "{(tmp / "out").as_posix()}"'
    )
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / NAME
    path.write_text(text, encoding="utf-8")
    return path


def _read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0, keep_default_na=False)


def _rows(out: Path, name: str, key: str) -> dict[str, dict[str, Any]]:
    """Return a table's rows by ``key``, in file order."""
    frame = _read(out, name)
    rows = frame.set_index(key).to_dict("index")
    return {str(k): {str(c): v for c, v in row.items()} for k, row in rows.items()}


def test_the_example(tmp_path: Path) -> None:
    result = run_experiment(_localise(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    for table in ("inputs", "portfolios", "risk", "frontier", "stability"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "in_sample"
    assert record["scalars"]["window_periods"]["value"] == 84.0
    portfolios = _rows(out, "portfolios", "portfolio")
    assert list(portfolios) == [
        "balanced", "cautious", "minimum_variance", "risk_parity", "maximum_diversification",
        "hrp", "maximum_sharpe",
    ]  # fmt: skip
    # The volatility contributions add up to each portfolio's volatility, the weights to 1.
    risk = _read(out, "risk")
    for name, part in risk.groupby("portfolio"):
        totals = portfolios[str(name)]
        assert part["volatility_contribution"].sum() == pytest.approx(
            totals["annual_volatility"], rel=1e-10
        )
        assert part["es_contribution"].sum() == pytest.approx(totals["es_per_period"], rel=1e-10)
        assert part["weight"].sum() == pytest.approx(1.0, abs=1e-9)
    # Imposed constraints hold; risk parity and HRP break the cash bound, and say so.
    assert portfolios["minimum_variance"]["constraints"] == "imposed"
    assert portfolios["minimum_variance"]["breaks"] == ""
    assert "government_bond (class) at its max 60%" in portfolios["maximum_sharpe"]["binding"]
    assert portfolios["hrp"]["constraints"] == "not taken by this method"
    assert str(portfolios["hrp"]["breaks"]).startswith("euro_cash ")
    assert portfolios["balanced"]["constraints"] == "a candidate: checked, not imposed"
    # Sharpe with a zero risk-free rate is return over volatility.
    row = portfolios["balanced"]
    assert row["sharpe"] == pytest.approx(row["annual_return"] / row["annual_volatility"])
    # The inputs: the window's means, and the expected return used is the same.
    inputs = _read(out, "inputs").set_index("block")
    assert (inputs["expected_source"] == "window mean").all()
    assert inputs["expected_return"].tolist() == pytest.approx(inputs["annual_mean"].tolist())
    assert (inputs["standard_error_of_mean"] > 0).all()
    # The frontier starts at minimum variance and keeps every constraint.
    frontier = _read(out, "frontier")
    assert len(frontier) == 7
    assert frontier["annual_volatility"].iloc[0] == pytest.approx(
        portfolios["minimum_variance"]["annual_volatility"], rel=1e-6
    )
    bonds = frontier["euro_gov_10y"] + frontier["german_gov_10y"]
    assert ((bonds >= 0.2 - 1e-8) & (bonds <= 0.6 + 1e-8)).all()
    assert (frontier["euro_cash"] <= 0.3 + 1e-8).all()
    # Stability: five methods by five blocks; the bound holds in every percentile.
    stability = _read(out, "stability")
    assert len(stability) == 5 * 5
    assert (stability["resamples"] == 200).all()
    cash = stability[(stability["block"] == "euro_cash") & (stability["method"] != "hrp")]
    assert cash[cash["method"] != "risk_parity"]["p95"].max() <= 0.3 + 1e-8
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    for phrase in ("in-sample", "not a recommendation", "Window: 2015-01 to 2021-12, 84 months",
                   "the least reliable input", "risk_parity, risk_budgeting and hrp do not take",
                   "200 stationary-bootstrap resamples"):  # fmt: skip
        assert phrase in notice, phrase


def test_the_same_seed_gives_the_same_stability(tmp_path: Path) -> None:
    # A named group too: the two equity blocks between 10 % and 70 % together.
    replace = {METHODS: 'methods = ["minimum_variance", "maximum_sharpe"]',
               "frontier_points = 7\n": "", "resamples = 200": "resamples = 100",
               BOUNDS_TABLE: GROUP + BOUNDS_TABLE}  # fmt: skip
    first = run_experiment(_localise(tmp_path / "a", **replace), kinds=KINDS, overwrite=False)
    again = run_experiment(_localise(tmp_path / "b", **replace), kinds=KINDS, overwrite=False)
    assert first.succeeded
    assert again.succeeded
    pd.testing.assert_frame_equal(
        _read(tmp_path / "a" / "out", "stability"), _read(tmp_path / "b" / "out", "stability")
    )
    for name, row in _rows(tmp_path / "a" / "out", "portfolios", "portfolio").items():
        assert row["breaks"] == "" or name in ("balanced", "cautious")


def test_typed_expected_returns_are_descriptive(tmp_path: Path) -> None:
    typed = (
        '[parameters.expected]\nsource = "typed"\nreturns = { us_equity = 0.06, '
        "developed_equity = 0.06, euro_gov_10y = 0.02, german_gov_10y = 0.02, euro_cash = 0.01 }"
    )
    path = _localise(
        tmp_path,
        **{
            '[parameters.expected]\nsource = "window"': typed,
            METHODS: 'methods = ["maximum_sharpe", "frontier"]',
            "risk_free = 0.0": "risk_free = 0.01",
        },
    )
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert record["outputs"]["portfolios.csv"]["tag"] == "descriptive"
    inputs = _rows(out, "inputs", "block")
    assert {row["expected_source"] for row in inputs.values()} == {"typed"}
    assert inputs["us_equity"]["expected_return"] == pytest.approx(0.06)
    # The typed returns are annual; the candidate's return is the weighted sum: 0.6 * 0.06 +
    # 0.4 * 0.02 = 0.044, and its Sharpe ratio uses the 1 % risk-free rate.
    row = _rows(out, "portfolios", "portfolio")["balanced"]
    assert row["annual_return"] == pytest.approx(0.044, abs=1e-12)
    assert row["sharpe"] == pytest.approx((0.044 - 0.01) / row["annual_volatility"])
    # The frontier's highest return: equities at most 80 % (bonds at least 20 %), so
    # 0.8 * 0.06 + 0.2 * 0.02 = 0.052.
    assert _read(out, "frontier")["annual_return"].iloc[-1] == pytest.approx(0.052, abs=1e-7)
    assert "typed by the owner" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_candidates_alone_and_no_constraints(tmp_path: Path) -> None:
    path = _localise(
        tmp_path,
        **{
            METHODS: "methods = []",
            "risk_free = 0.0\nfrontier_points = 7\n": "",
            '[parameters.expected]\nsource = "window"\n': "",
            "[parameters.constraints.classes]\ngovernment_bond = [0.2, 0.6]\n": "",
            "[parameters.constraints.bounds]\neuro_cash = [0.0, 0.3]\n": "",
        },
    )
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    assert not (out / "stability.csv").exists()
    assert not (out / "frontier.csv").exists()
    raw = pd.read_csv(out / "portfolios.csv", index_col=0)
    assert raw["annual_return"].isna().all()
    assert raw["sharpe"].isna().all()
    assert _read(out, "inputs")["expected_source"].eq("").all()


def test_methods_without_stated_constraints(tmp_path: Path) -> None:
    path = _localise(
        tmp_path,
        **{
            METHODS: 'methods = ["minimum_variance", "hrp"]',
            "risk_free = 0.0\nfrontier_points = 7\n": "",
            '[parameters.expected]\nsource = "window"\n': "",
            "[parameters.constraints.classes]\ngovernment_bond = [0.2, 0.6]\n": "",
            "[parameters.constraints.bounds]\neuro_cash = [0.0, 0.3]\n": "",
            "resamples = 200": "resamples = 100",
        },
    )
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    portfolios = _rows(out, "portfolios", "portfolio")
    assert portfolios["minimum_variance"]["constraints"] == "none stated"
    assert portfolios["hrp"]["constraints"] == "none stated"
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "do not take bounds" not in notice


def test_a_jst_run_in_years(tmp_path: Path) -> None:
    inputs = (CONFIGS / NAME).read_text(encoding="utf-8")
    start, end = inputs.index("[inputs]"), inputs.index("[parameters]")
    text = (
        inputs[:start]
        + '[inputs]\njst = "../../examples/data/blocks/JSTdatasetR6.xlsx"\n\n'
        + inputs[end:]
    )
    raw = tomllib.loads(text)
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        f'"{ROOT.as_posix()}/{raw["output"]["directory"][6:]}"',
        f'"{(tmp_path / "out").as_posix()}"',
    )
    for old, new in {
        '["us_equity", "developed_equity", "euro_gov_10y", "german_gov_10y", "euro_cash"]': (
            '["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita"]'
        ),
        'currency = "EUR"': 'currency = "native"',
        "window_start = 2015-01-01": "window_start = 1901-01-01",
        "window_end = 2021-12-31": "window_end = 1950-12-31",
        METHODS: 'methods = ["minimum_variance", "risk_parity"]',
        "risk_free = 0.0\nfrontier_points = 7\n": "",
        '[parameters.expected]\nsource = "window"\n': "",
        "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }": (
            "balanced = { jst_equity_ita = 0.6, jst_bonds_ita = 0.4 }"
        ),
        "cautious = { developed_equity = 0.3, euro_gov_10y = 0.3, german_gov_10y = 0.2, "
        "euro_cash = 0.2 }\n": "",
        "government_bond = [0.2, 0.6]": "government_bond = [0.2, 0.5]",
        "euro_cash = [0.0, 0.3]": "jst_bills_ita = [0.0, 0.3]",
        "resamples = 200": "resamples = 100",
        "mean_block_length = 6": "mean_block_length = 2",
    }.items():
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / NAME
    path.write_text(text, encoding="utf-8")
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    notice = (tmp_path / "out" / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Window: 1901 to 1950, 50 years" in notice
    assert "nominal returns in EUR" in notice
    assert "Jorda-Schularick-Taylor" in notice or "JST" in notice


WINDOW = '[parameters.expected]\nsource = "window"'
TYPED_SOME = '[parameters.expected]\nsource = "typed"\nreturns = { us_equity = 0.05 }'
TYPED_BAD = '[parameters.expected]\nsource = "typed"\nreturns = 3'
BOUNDS = "[parameters.constraints.bounds]\neuro_cash = [0.0, 0.3]\n"
BAD_GROUP = '[parameters.constraints.groups]\ncore = { blocks = ["gold"], range = [0, 1] }\n'


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"window_start = 2015-01-01": "window_start = 2022-01-01"}, "must not be after"),
        ({'currency = "EUR"': 'currency = "native"'}, "several currencies"),
        ({METHODS: 'methods = "hrp"'}, "methods must be a list"),
        ({METHODS: 'methods = ["hrp", "magic"]'}, r"unknown methods \['magic'\]"),
        ({METHODS: 'methods = ["hrp", "hrp"]'}, "listed twice"),
        ({"balanced = {": "hrp = {"}, r"named like a method: \['hrp'\]"),
        ({'[parameters.expected]\nsource = "window"\n': ""}, "need expected returns"),
        (
            {METHODS: 'methods = ["hrp"]', "risk_free = 0.0\nfrontier_points = 7\n": ""},
            "expected is used by maximum_sharpe and frontier only",
        ),
        (
            {METHODS: 'methods = ["maximum_sharpe"]', "risk_free = 0.0\nfrontier_points = 7\n": ""},
            "needs an annual risk_free rate",
        ),
        (
            {METHODS: 'methods = ["frontier"]', "risk_free = 0.0\nfrontier_points = 7\n": ""},
            "frontier needs frontier_points",
        ),
        ({METHODS: 'methods = ["maximum_sharpe"]'}, "frontier_points goes with the frontier"),
        ({"es_confidence = 0.95": "es_confidence = 1.0"}, "es_confidence must be between"),
        ({"mean_block_length = 6": "mean_block_length = 0.5"}, "at least 1 period"),
        ({"resamples = 200": "resamples = 50"}, "resamples"),
        ({'source = "window"': 'source = "window"\nreturns = {}'}, "returns"),
        ({'[parameters.expected]\nsource = "window"': TYPED_SOME}, "every chosen block"),
        ({WINDOW: TYPED_BAD}, "expected.returns must be a table"),
        ({"euro_cash = [0.0, 0.3]": "us_bonds = [0.0, 0.3]"}, "us_bonds is not a chosen block"),
        ({"euro_cash = [0.0, 0.3]": "euro_cash = [0.4, 0.3]"}, r"\[min, max\] with 0 <= min"),
        ({"euro_cash = [0.0, 0.3]": "euro_cash = 0.3"}, r"\[min, max\]"),
        ({"government_bond = [0.2, 0.6]": "gold = [0.0, 0.1]"}, "no chosen block is gold"),
        ({BOUNDS: "[parameters.constraints.groups]\ncore = 3\n"}, "groups.core must be a table"),
        ({BOUNDS: BAD_GROUP}, "non-empty list of chosen blocks"),
        (
            {
                "[parameters.constraints.bounds]\neuro_cash = [0.0, 0.3]\n": (
                    "[parameters.constraints]\nbounds = 3\n"
                ),
                "[parameters.constraints.classes]\ngovernment_bond = [0.2, 0.6]\n": "",
            },
            "constraints.bounds must be a table",
        ),
    ],
)
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(tmp_path, **replace), kinds=KINDS)


def test_more_refusals(tmp_path: Path) -> None:
    # Neither a method nor a candidate.
    text = _localise(
        tmp_path / "a",
        **{METHODS: "methods = []", "risk_free = 0.0\nfrontier_points = 7\n": "",
           '[parameters.expected]\nsource = "window"\n': ""},
    ).read_text(encoding="utf-8")  # fmt: skip
    start = text.index("[parameters.candidates]")
    end = text.index("[parameters.constraints.classes]")
    path = tmp_path / "a" / NAME
    path.write_text(text[:start] + text[end:], encoding="utf-8")
    with pytest.raises(ValidationError, match="at least one method or one candidate"):
        validate_experiment(path, kinds=KINDS)
    # risk_free without expected returns.
    bare = _localise(
        tmp_path / "b",
        **{METHODS: 'methods = ["hrp"]', "frontier_points = 7\n": "",
           '[parameters.expected]\nsource = "window"\n': ""},
    )  # fmt: skip
    with pytest.raises(ValidationError, match="risk_free goes with expected returns"):
        validate_experiment(bare, kinds=KINDS)
    # expected and constraints must be tables.
    for old, new, message in (
        ('[parameters.expected]\nsource = "window"\n', "", "expected must be a table"),
        ("[parameters.constraints.classes]\ngovernment_bond = [0.2, 0.6]\n", "", "constraints"),
    ):
        folder = tmp_path / message.replace(" ", "_")
        text = _localise(folder, **{old: new}).read_text(encoding="utf-8")
        key = "expected" if "expected" in message else "constraints"
        text = text.replace("es_confidence = 0.95", f"es_confidence = 0.95\n{key} = 3")
        if key == "constraints":
            text = text.replace("[parameters.constraints.bounds]\neuro_cash = [0.0, 0.3]\n", "")
        path = folder / NAME
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError, match=message):
            validate_experiment(path, kinds=KINDS)


def test_two_jst_countries_are_refused(tmp_path: Path) -> None:
    path = _localise(
        tmp_path,
        **{
            '["us_equity", "developed_equity", "euro_gov_10y", "german_gov_10y", "euro_cash"]': (
                '["jst_equity_ita", "jst_equity_deu"]'
            ),
            'currency = "EUR"': 'currency = "native"',
        },
    )
    with pytest.raises(ValidationError, match="one country's blocks"):
        validate_experiment(path, kinds=KINDS)


# ------------------------------------------------------------------------------ 22.10d
BLACK_LITTERMAN = (
    '[parameters.expected]\nsource = "black_litterman"\nrisk_aversion = 2.5\ntau = 0.05\n'
    "market = { us_equity = 0.3, developed_equity = 0.3, euro_gov_10y = 0.2, "
    "german_gov_10y = 0.1, euro_cash = 0.1 }\n"
    'views = [{ long = "us_equity", short = "developed_equity", excess = 0.02 }]'
)
FROM = (
    "[parameters.turnover]\nmost = 0.2\nfrom = { us_equity = 0.2, developed_equity = 0.2, "
    "euro_gov_10y = 0.2, german_gov_10y = 0.2, euro_cash = 0.2 }\n\n"
)
BUDGETS = (
    "[parameters.risk_budgets]\nus_equity = 0.3\ndeveloped_equity = 0.3\neuro_gov_10y = 0.2\n"
    "german_gov_10y = 0.1\neuro_cash = 0.1\n\n"
)


def test_black_litterman_moves_one_view_halfway(tmp_path: Path) -> None:
    path = _localise(
        tmp_path,
        **{WINDOW: BLACK_LITTERMAN, METHODS: 'methods = ["maximum_sharpe", "frontier"]',
           "risk_free = 0.0": "risk_free = 0.01"},
    )  # fmt: skip
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert record["outputs"]["black_litterman.csv"]["tag"] == "descriptive"
    assert record["outputs"]["portfolios.csv"]["tag"] == "descriptive"
    table = _read(out, "black_litterman").set_index("row")
    prior, posterior = (number(table, "view_1", c) for c in ("prior", "posterior"))
    # One view with Omega = diag(tau P Sigma P'): the posterior spread is halfway between the
    # market's and the view's.
    assert posterior == pytest.approx((prior + 0.02) / 2, abs=1e-12)
    inputs = _rows(out, "inputs", "block")
    for name, row in inputs.items():
        assert row["expected_source"] == "black-litterman"
        assert row["expected_return"] == pytest.approx(
            number(table, name, "posterior") + 0.01, abs=1e-12
        )
    assert "Black-Litterman" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_risk_budgets_give_each_block_its_share(tmp_path: Path) -> None:
    path = _localise(tmp_path, **{METHODS: 'methods = ["risk_budgeting", "maximum_sharpe",\n'
                                  '           "frontier"]', BOUNDS_TABLE:
                                  BUDGETS + BOUNDS_TABLE})  # fmt: skip
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    risk = _read(tmp_path / "out", "risk")
    part = risk[risk["portfolio"] == "risk_budgeting"].set_index("block")
    shares = {"us_equity": 0.3, "developed_equity": 0.3, "euro_gov_10y": 0.2,
              "german_gov_10y": 0.1, "euro_cash": 0.1}  # fmt: skip
    for name, share in shares.items():
        assert part.loc[name, "volatility_share"] == pytest.approx(share, abs=1e-8)
    row = _rows(tmp_path / "out", "portfolios", "portfolio")["risk_budgeting"]
    assert row["constraints"] == "not taken by this method"


def test_turnover_binds_minimum_variance_and_is_checked_elsewhere(tmp_path: Path) -> None:
    path = _localise(tmp_path, **{BOUNDS_TABLE: FROM + BOUNDS_TABLE})
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    rows = _rows(out, "portfolios", "portfolio")
    assert rows["minimum_variance"]["turnover"] <= 0.2 + 1e-7
    assert rows["minimum_variance"]["constraints"] == "imposed"
    assert rows["maximum_sharpe"]["constraints"] == "imposed, turnover checked only"
    for name, row in rows.items():
        if row["turnover"] > 0.2 + 1e-7:
            assert "turnover" in row["breaks"], name
    frontier = _read(out, "frontier")
    blocks = ["us_equity", "developed_equity", "euro_gov_10y", "german_gov_10y", "euro_cash"]
    moved = (frontier[blocks] - 0.2).abs().sum(axis=1)
    assert (moved <= 0.2 + 1e-6).all()
    assert "turnover" in (out / "NOTICE.txt").read_text(encoding="utf-8").lower()


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({METHODS: 'methods = ["risk_budgeting"]', "risk_free = 0.0\nfrontier_points = 7\n": "",
          '[parameters.expected]\nsource = "window"\n': ""}, "needs risk_budgets"),
        ({BOUNDS_TABLE: BUDGETS + BOUNDS_TABLE}, "risk_budgets goes with"),
        ({METHODS: 'methods = ["risk_budgeting"]', "risk_free = 0.0\nfrontier_points = 7\n": "",
          '[parameters.expected]\nsource = "window"\n': "",
          BOUNDS_TABLE: BUDGETS.replace("0.3\ndev", "0.4\ndev") + BOUNDS_TABLE}, "sum to 1"),
        ({BOUNDS_TABLE: BUDGETS.replace("euro_cash = 0.1\n", "gold = 0.1\n") + BOUNDS_TABLE},
         "risk_budgets"),
        ({BOUNDS_TABLE: FROM.replace("most = 0.2", "most = -0.1") + BOUNDS_TABLE}, "most"),
        ({BOUNDS_TABLE: FROM.replace("euro_cash = 0.2 }", "euro_cash = 0.3 }") + BOUNDS_TABLE},
         "sum to 1"),
        ({BOUNDS_TABLE: FROM.replace(", euro_cash = 0.2 }", " }") + BOUNDS_TABLE},
         "every chosen block"),
        ({WINDOW: BLACK_LITTERMAN, "risk_free = 0.0\n": ""}, "risk_free"),
        ({WINDOW: BLACK_LITTERMAN.replace("euro_cash = 0.1 }", "euro_cash = 0.2 }")},
         "sum to 1"),
        ({WINDOW: BLACK_LITTERMAN.replace('long = "us_equity"', 'long = "gold"')},
         "not chosen"),
        ({WINDOW: BLACK_LITTERMAN.replace('short = "developed_equity"', 'short = "us_equity"')},
         "long and short"),
        ({WINDOW: BLACK_LITTERMAN.replace("tau = 0.05", "tau = 0.0")}, "tau"),
    ],
)  # fmt: skip
def test_refusals_of_the_new_keys(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(tmp_path, **replace), kinds=KINDS)
