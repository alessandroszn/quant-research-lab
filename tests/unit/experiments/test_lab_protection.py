"""Protected sleeves in ``history_lab`` and ``future_lab`` (design note 17.7, step 17.7b).

The library's sleeve is checked against the note's hand examples in
``tests/unit/derivatives/test_protection.py``. Here the kinds' wiring is checked by second
routes:

- in history, the sleeve's returns are rebuilt from plain runs of its block and of the euro cash
  block, the first roll's volatility and rate by plain NumPy, and the unprotected comparison is a
  plain run of the same weights from the same month;
- a run that ends a year earlier has the same rolls (no look-ahead);
- in the future lab, the typed paths are drawn again with the run's seed, and the sleeves'
  drawdowns and the sensitivity's changed sleeves are rebuilt from them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import Strategy, protected_returns, trailing_volatility
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _protection as pr
from qrlab.lab import simulate_typed, typed_moments
from qrlab.simulation import MAX_CELLS

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
INPUTS = {
    "kf_developed": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
    "yc_9y": "yc_aaa_spot_9y.csv",
    "yc_10y": "yc_aaa_spot_10y.csv",
}
PLAIN = """[parameters]
blocks = ["developed_equity"]
currency = "EUR"
real = false
capital_gains_tax = 0.0
initial_value = 100
horizons = [1, 3]

[parameters.weights]
developed_equity = 1.0

[parameters.policy]
type = "buy_and_hold"

[parameters.costs]
proportional = 0.0
fixed = 0.0
"""
SLEEVE = """
[parameters.protection.equity_put90]
block = "developed_equity"
strategy = "put"
put_strike = 0.90
roll_every = 3
volatility = { rule = "realised", window = 24, ratio = 1.2 }
skew = 0.15
spread_points = 1.0
rate = { source = "euro_cash" }
"""
HISTORY = PLAIN.replace("developed_equity = 1.0", "equity_put90 = 1.0") + SLEEVE


def _config(
    tmp: Path, body: str, *, out: str, kind: str = "history_lab",
    replace: Mapping[str, str] | None = None,
) -> Path:  # fmt: skip
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    inputs = INPUTS if kind == "history_lab" else {}
    lines = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in inputs.items())
    seed = "seed = 1777\n" if kind == "future_lab" else ""
    text = (
        f'[experiment]\nname = "lab"\nkind = "{kind}"\nhypothesis = "descriptive"\n{seed}\n'
        f"[inputs]\n{lines}\n\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"lab-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(tmp: Path, body: str, *, out: str, kind: str = "history_lab",
         replace: Mapping[str, str] | None = None) -> Path:  # fmt: skip
    result = run_experiment(_config(tmp, body, out=out, kind=kind, replace=replace),
                            kinds=KINDS, overwrite=False)  # fmt: skip
    assert result.succeeded, result.record["error"]
    return tmp / "results" / out


def _scalars(folder: Path) -> dict[str, object]:
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    return {k: v["value"] for k, v in record["scalars"].items()}


def _path(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "path.csv", index_col=0, parse_dates=True)


def test_a_put_sleeve_through_history(tmp_path: Path) -> None:
    equity = _path(_run(tmp_path, PLAIN, out="equity"))["net_return"].iloc[1:]
    cash_run = _run(tmp_path, PLAIN, out="cash", replace={
        'blocks = ["developed_equity"]': 'blocks = ["euro_cash"]',
        "developed_equity = 1.0": "euro_cash = 1.0",
    })  # fmt: skip
    cash = _path(cash_run)["net_return"].iloc[1:]
    out = _run(tmp_path, HISTORY, out="protected")
    dates = pd.DatetimeIndex([equity.index[0] - pd.offsets.MonthEnd(1), *equity.index])
    rates = 12 * np.log1p(cash.reindex(dates).to_numpy())
    vol = 1.2 * trailing_volatility(equity.to_numpy(), window=24, periods_per_year=12)
    first = next(t for t in range(24, len(dates)) if np.isfinite(rates[t]))
    expected = protected_returns(
        equity.to_numpy()[first:], rates=rates[first:], volatility=vol[first:],
        strategy=Strategy("put", 0.9, None, 3, 0.15, 0.01), periods_per_year=12,
    )  # fmt: skip
    path = _path(out)
    assert path.index[0] == dates[first]
    assert path["net_return"].iloc[1:].to_numpy() == pytest.approx(expected.returns, abs=1e-12)
    assert path["weight_equity_put90"].iloc[1:].to_numpy() == pytest.approx(1.0)
    scalars = _scalars(out)
    assert scalars["protection_first_roll"] == f"{dates[first]:%Y-%m}"
    rolls = pd.read_csv(out / "rolls.csv", index_col=0)
    assert len(rolls) == len(expected.roll_dates)
    one = rolls.iloc[0]
    realised = np.log1p(equity.to_numpy()[first - 24 : first]).std(ddof=1) * math.sqrt(12)
    rate = 12 * math.log1p(cash.loc[dates[first]])
    assert one["rate"] == pytest.approx(rate, abs=1e-14)
    forward = math.exp(rate * 0.25)
    assert one["put_volatility"] == pytest.approx(
        max(1.2 * realised - 0.15 * math.log(0.9 / forward), 0.01), abs=1e-13
    )
    assert one["date"] == f"{dates[first]:%Y-%m}"
    assert bool(rolls["expired"].iloc[0])
    # the comparison: the block alone from the same month, and the sleeve's own run
    plain = _run(tmp_path, PLAIN, out="from-first", replace={
        "horizons = [1, 3]": f"horizons = [1, 3]\nstart = {path.index[1]:%Y-%m-%d}",
    })  # fmt: skip
    summary = pd.read_csv(plain / "summary.csv", index_col=0).loc["net_nominal"]
    assert path["net_without"].to_numpy() == pytest.approx(
        _path(plain)["net"].to_numpy(), rel=1e-12
    )
    assert "net_real_without" not in path.columns  # a nominal run
    protected_summary = pd.read_csv(out / "summary.csv", index_col=0).loc["net_nominal"]
    table = pd.read_csv(out / "protection.csv", index_col=0)
    for measure in ("annualised_return", "annualised_volatility", "max_drawdown"):
        assert table.loc[measure, "without"] == pytest.approx(summary[measure], abs=1e-12)
        assert table.loc[measure, "with"] == pytest.approx(protected_summary[measure], abs=1e-12)
    assert table.loc["max_drawdown", "difference"] == pytest.approx(
        protected_summary["max_drawdown"] - summary["max_drawdown"], abs=1e-12
    )
    years = len(expected.roll_dates) / 4
    assert table.loc["equity_put90_premiums_a_year", "with"] == pytest.approx(
        expected.premium.sum() / years, abs=1e-12
    )
    assert table.loc["equity_put90_share_paid_off", "with"] == pytest.approx(
        float(np.mean(expected.put_payoff[np.isfinite(expected.put_payoff)] > 0))
    )
    assert set(table["group"]) == {"portfolio", "cost"} | ({"episode"} & set(table["group"]))
    sensitivity = pd.read_csv(out / "protection_sensitivity.csv", index_col=0)
    assert list(sensitivity.index) == ["base", "ratio_down", "ratio_up", "no_skew"]
    assert sensitivity.loc["base", "annualised_return"] == pytest.approx(
        protected_summary["annualised_return"], abs=1e-12
    )
    # a dearer option costs more: the ratio up returns less than the ratio down
    up, down = sensitivity["annualised_return"].loc[["ratio_up", "ratio_down"]].to_numpy()
    assert up < down
    assert sensitivity["applicable"].all()
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "hypothetical option" in notice


def test_a_later_month_never_moves_an_earlier_roll(tmp_path: Path) -> None:
    full = _run(tmp_path, HISTORY, out="full")
    last = _path(full).index[-1]
    shorter = _run(tmp_path, HISTORY, out="shorter", replace={
        "horizons = [1, 3]": f"horizons = [1, 3]\nend = {last - pd.offsets.MonthEnd(12):%Y-%m-%d}",
    })  # fmt: skip
    a = pd.read_csv(full / "rolls.csv", index_col=0)
    b = pd.read_csv(shorter / "rolls.csv", index_col=0)
    assert len(b) == len(a) - 4
    columns = ["date", "put_strike", "put_volatility", "rate", "put_ask", "put_mid", "premium"]
    pd.testing.assert_frame_equal(a.loc[b.index, columns], b[columns])
    done = b.index[b["expired"]]
    assert a.loc[done, "put_payoff"].to_numpy() == pytest.approx(b.loc[done, "put_payoff"])
    path_a, path_b = _path(full), _path(shorter)
    assert path_b["net_return"].to_numpy() == pytest.approx(
        path_a["net_return"].loc[path_b.index].to_numpy(), abs=1e-15, nan_ok=True
    )


def test_with_start_the_window_reads_the_months_before(tmp_path: Path) -> None:
    """17.7d: a start after the data's first month begins the run there, priced from before."""
    full = _run(tmp_path, HISTORY, out="full")
    first = _path(full).index[0]  # the first roll without a start
    later = first + pd.offsets.MonthEnd(12)  # four quarterly rolls later
    started = _run(tmp_path, HISTORY, out="started", replace={
        "horizons = [1, 3]": f"horizons = [1, 3]\nstart = {later + pd.Timedelta(days=1):%Y-%m-%d}",
    })  # fmt: skip
    assert _path(started).index[0] == later  # not 24 months after the start
    a = pd.read_csv(full / "rolls.csv", index_col=0)
    b = pd.read_csv(started / "rolls.csv", index_col=0)
    columns = ["date", "put_strike", "put_volatility", "rate", "put_ask", "put_mid", "premium",
               "put_payoff", "expired"]  # fmt: skip
    same = a.iloc[4:][columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(same, b[columns].reset_index(drop=True))
    assert _scalars(started)["protection_first_roll"] == f"{later:%Y-%m}"
    # A start at the data's first month changes nothing.
    month = _path(_run(tmp_path, PLAIN, out="plain")).index[1]  # the first month's end
    early = _run(tmp_path, HISTORY, out="early", replace={
        "horizons = [1, 3]": f"horizons = [1, 3]\nstart = {month:%Y-%m}-01",
    })  # fmt: skip
    for name in ("path.csv", "rolls.csv", "protection.csv", "summary.csv"):
        assert (early / name).read_bytes() == (full / name).read_bytes(), name


TWO = """[parameters]
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = true
capital_gains_tax = 0.26
initial_value = 10000
horizons = [1, 3]

[parameters.weights]
developed_equity = 0.2
equity_collar = 0.3
equity_put = 0.1
euro_gov_10y = 0.4

[parameters.policy]
type = "calendar"
every = 12

[parameters.costs]
proportional = 0.001
fixed = 0.0

[parameters.protection.equity_collar]
block = "developed_equity"
strategy = "collar"
put_strike = 0.9
call_strike = 1.1
roll_every = 3
volatility = { rule = "constant", value = 0.18 }
skew = 0.1
spread_points = 0.5
rate = { source = "fixed", value = 0.02 }

[parameters.protection.equity_put]
block = "developed_equity"
strategy = "put"
put_strike = 0.95
roll_every = 1
volatility = { rule = "constant", value = 0.2 }
skew = 0.0
spread_points = 0.0
rate = { source = "fixed", value = 0.01 }
"""


def test_two_sleeves_beside_their_block_in_real_terms(tmp_path: Path) -> None:
    out = _run(tmp_path, TWO, out="two")
    plain = _run(tmp_path, TWO.split("\n[parameters.protection")[0], out="plain", replace={
        "developed_equity = 0.2\nequity_collar = 0.3\nequity_put = 0.1\n":
            "developed_equity = 0.6\n",
    })  # fmt: skip
    path, plain_path = _path(out), _path(plain)
    assert path.index.equals(plain_path.index)  # a constant rule needs no months before
    for column in ("net", "net_real"):
        assert path[f"{column}_without"].to_numpy() == pytest.approx(
            plain_path[column].to_numpy(), rel=1e-12
        )
    table = pd.read_csv(out / "protection.csv", index_col=0)
    summary = pd.read_csv(plain / "summary.csv", index_col=0).loc["net_real"]
    for measure in ("annualised_return", "annualised_volatility", "max_drawdown"):
        assert table.loc[measure, "without"] == pytest.approx(summary[measure], abs=1e-12)
    rolls = pd.read_csv(out / "rolls.csv", index_col=0)
    assert rolls.groupby("sleeve").size().to_dict() == {
        "equity_collar": math.ceil((len(path) - 1) / 3), "equity_put": len(path) - 1,
    }  # fmt: skip
    collar = rolls[rolls["sleeve"] == "equity_collar"]
    assert collar["call_strike"].to_numpy() == pytest.approx(1.1, abs=1e-14)
    assert (collar["call_bid"] < collar["call_mid"]).all()
    for name in ("equity_collar", "equity_put"):
        assert f"{name}_premiums_a_year" in table.index
    # the sleeves in real terms are deflated like their block
    blocks = pd.read_csv(out / "episode_blocks.csv", index_col=0)
    assert {"equity_collar", "equity_put"} <= set(blocks.columns)
    sensitivity = pd.read_csv(out / "protection_sensitivity.csv", index_col=0)
    assert sensitivity["applicable"].all()
    assert sensitivity.loc["no_skew", "annualised_return"] != pytest.approx(
        sensitivity.loc["base", "annualised_return"]
    )


def test_a_ratio_too_low_to_lower(tmp_path: Path) -> None:
    out = _run(tmp_path, HISTORY, out="low", replace={"ratio = 1.2": "ratio = 0.2"})
    sensitivity = pd.read_csv(out / "protection_sensitivity.csv", index_col=0)
    assert not sensitivity.loc["ratio_down", "applicable"]
    assert np.isnan(sensitivity["annualised_return"].to_numpy()[1])
    assert sensitivity.loc["ratio_up", "applicable"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('strategy = "put"', 'strategy = "swap"', "strategy"),
        ('strategy = "put"', 'strategy = "collar"', "call_strike"),
        ("put_strike = 0.90", "put_strike = 0.0", "put_strike"),
        ("skew = 0.15", "skew = -0.15", "skew"),
        ("roll_every = 3", "roll_every = 0", "roll_every"),
        ('block = "developed_equity"', 'block = "euro_cash"', "not among the blocks"),
        ("[parameters.protection.equity_put90]", "[parameters.protection.developed_equity]",
         "differ"),
        ('rule = "realised", window = 24', 'rule = "assumed", window = 24', "rule"),
        ("window = 24", "window = 1", "window"),
        ("window = 24", "window = 600", "data end before"),
        ("ratio = 1.2", "ratio = 0.0", "ratio"),
        ('{ rule = "realised", window = 24, ratio = 1.2 }', '{ rule = "constant", value = 0.0 }',
         "value"),
        ('{ rule = "realised", window = 24, ratio = 1.2 }', "0.2", "volatility must be a table"),
        ('{ source = "euro_cash" }', '{ source = "bund" }', "source"),
        ('{ source = "euro_cash" }', "0.02", "rate must be a table"),
        ('currency = "EUR"', 'currency = "USD"', "currency"),
        ("equity_put90 = 1.0", "equity_put90 = 0.5", "add up to 1"),
    ],
)  # fmt: skip
def test_protection_parameters_are_checked(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    config = _config(tmp_path, HISTORY, out="bad", replace={old: new})
    if message == "data end before":  # found only when the data are loaded
        run = run_experiment(config, kinds=KINDS, overwrite=False)
        assert not run.succeeded
        assert message in str(run.record["error"])
        return
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_protection_needs_monthly_blocks_and_at_most_three_sleeves(tmp_path: Path) -> None:
    many = HISTORY + "".join(SLEEVE.replace("equity_put90", f"extra{i}") for i in range(3))
    with pytest.raises(ValidationError, match="at most 3"):
        validate_experiment(_config(tmp_path, many, out="many"), kinds=KINDS)
    jst = (
        HISTORY.replace('blocks = ["developed_equity"]', 'blocks = ["jst_equity_ita"]')
        .replace('block = "developed_equity"', 'block = "jst_equity_ita"')
        .replace('currency = "EUR"', 'currency = "native"')
    )
    with pytest.raises(ValidationError, match="monthly"):
        validate_experiment(_config(tmp_path, jst, out="jst"), kinds=KINDS)
    empty = PLAIN + "\n[parameters.protection]\n"
    with pytest.raises(ValidationError, match="protection must be a table"):
        validate_experiment(_config(tmp_path, empty, out="empty"), kinds=KINDS)
    not_table = PLAIN + '\n[parameters.protection]\nequity = "put"\n'
    with pytest.raises(ValidationError, match="must be a table"):
        validate_experiment(_config(tmp_path, not_table, out="flat"), kinds=KINDS)


FUTURE = """[parameters]
blocks = ["developed_equity", "euro_cash"]
currency = "EUR"
paths = 400
start = 2026-12-31
goal_real = 100000
percentiles = [5, 50, 95]
early_periods = 12
flows = []

[parameters.candidates.equity]
developed_equity = 1.0

[parameters.candidates.put]
equity_put = 1.0

[parameters.candidates.collar]
equity_collar = 1.0

[parameters.assumptions]
method = "typed"
means = { developed_equity = 0.05, euro_cash = 0.02 }
volatilities = { developed_equity = 0.16, euro_cash = 0.005 }
correlation = [[1.0, 0.0], [0.0, 1.0]]
engine = "normal"
inflation = 0.02

[parameters.plan]
initial_wealth = 100000
flow_timing = "start"
rebalance_every = 0
annual_cost = 0.0
capital_gains_tax = 0.0
wealth_tax = 0.0
horizon_years = 5

[parameters.protection.equity_put]
block = "developed_equity"
strategy = "put"
put_strike = 0.9
roll_every = 3
volatility = { rule = "assumed", ratio = 1.1 }
skew = 0.1
spread_points = 1.0
rate = { source = "fixed", value = 0.02 }

[parameters.protection.equity_collar]
block = "developed_equity"
strategy = "zero_cost_collar"
put_strike = 0.9
roll_every = 6
volatility = { rule = "constant", value = 0.2 }
skew = 0.1
spread_points = 0.5
rate = { source = "euro_cash" }
"""
_PATHS, _PERIODS = 400, 60


def _redrawn() -> tuple[np.ndarray, np.ndarray]:
    names = ["developed_equity", "euro_cash"]
    moments = typed_moments(
        pd.Series([0.05, 0.02], index=names), pd.Series([0.16, 0.005], index=names),
        pd.DataFrame(np.eye(2), index=names, columns=names), periods_per_year=12,
    )  # fmt: skip
    sim = simulate_typed(
        moments, engine="normal", dof=None, paths=_PATHS, periods=_PERIODS,
        rng=np.random.default_rng(1777), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    return sim.returns.returns[:, :, 0], sim.returns.returns[:, :, 1]


def _sleeves(equity: np.ndarray, cash: np.ndarray, *, vol_up: float = 1.0) -> dict[str, np.ndarray]:
    vol = np.full(_PERIODS + 1, 1.1 * 0.16 * vol_up)
    put = protected_returns(
        equity, rates=np.full(_PERIODS + 1, 0.02), volatility=vol,
        strategy=Strategy("put", 0.9, None, 3, 0.1, 0.01), periods_per_year=12,
    )  # fmt: skip
    rates = np.concatenate([np.full((_PATHS, 1), 0.02), 12 * np.log1p(cash)], axis=1)
    collar = protected_returns(
        equity, rates=rates, volatility=np.full(_PERIODS + 1, 0.2),
        strategy=Strategy("collar", 0.9, "zero_cost", 6, 0.1, 0.005), periods_per_year=12,
    )  # fmt: skip
    return {"equity": equity, "put": put.returns, "collar": collar.returns}


def _falls(returns: np.ndarray) -> np.ndarray:
    nominal = np.concatenate([np.ones((len(returns), 1)), np.cumprod(1 + returns, axis=1)], axis=1)
    real = nominal / 1.02 ** (np.arange(_PERIODS + 1) / 12)
    return np.asarray((real / np.maximum.accumulate(real, axis=1) - 1).min(axis=1))


def test_sleeves_on_the_future_labs_paths(tmp_path: Path) -> None:
    out = _run(tmp_path, FUTURE, out="future", kind="future_lab")
    equity, cash = _redrawn()
    drawdowns = pd.read_csv(out / "drawdowns.csv", index_col=0)
    assert list(drawdowns.index) == ["equity", "put", "collar"]
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    for name, returns in _sleeves(equity, cash).items():
        falls = _falls(returns)
        row = drawdowns.loc[name]
        for level in (5, 50, 95):
            assert row[f"max_drawdown_p{level}"] == pytest.approx(
                np.percentile(falls, level), abs=1e-12
            )
        for depth in (20, 30):
            share = float((falls < -depth / 100).mean())
            assert row[f"p_deeper_{depth}"] == pytest.approx(share)
            assert row[f"p_deeper_{depth}_se"] == pytest.approx(
                math.sqrt(share * (1 - share) / _PATHS)
            )
        terminal = 100000 * np.prod(1 + returns, axis=1) / 1.02**5
        assert candidates.loc[name, "real_p50"] == pytest.approx(np.median(terminal), rel=1e-12)
    paired = pd.read_csv(out / "paired.csv", index_col=0)
    assert list(paired.index) == ["put", "collar"]
    assert "hypothetical option" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_the_sensitivity_recomputes_the_sleeves(tmp_path: Path) -> None:
    out = _run(tmp_path, FUTURE.replace("flows = []", "flows = []\nsensitivity = true"),
               out="sensitive", kind="future_lab")  # fmt: skip
    table = pd.read_csv(out / "sensitivity.csv")
    candidates = pd.read_csv(out / "candidates.csv", index_col=0)
    base = table[table["change"] == "base"].set_index("candidate")
    assert base["p_goal"].to_dict() == candidates["p_goal"].to_dict()
    equity, cash = _redrawn()
    mu = np.array([0.05, 0.02]) / 12
    stretched = [
        np.expm1(mu[i] + 1.25 * (np.log1p(x) - mu[i])) for i, x in enumerate((equity, cash))
    ]
    changed = _sleeves(stretched[0], stretched[1], vol_up=1.25)
    vol_up = table[table["change"] == "vol_up"].set_index("candidate")
    for name, returns in changed.items():
        terminal = 100000 * np.prod(1 + returns, axis=1) / 1.02**5
        assert vol_up.loc[name, "median_real"] == pytest.approx(np.median(terminal), rel=1e-12)


def test_every_future_lab_run_has_drawdowns(tmp_path: Path) -> None:
    plain = FUTURE.split("\n[parameters.protection")[0].replace(
        "[parameters.candidates.put]\nequity_put = 1.0\n\n[parameters.candidates.collar]\n"
        "equity_collar = 1.0\n",
        "",
    )
    out = _run(tmp_path, plain, out="plain-future", kind="future_lab")
    drawdowns = pd.read_csv(out / "drawdowns.csv", index_col=0)
    falls = _falls(_redrawn()[0])
    assert drawdowns.loc["equity", "max_drawdown_p50"] == pytest.approx(np.median(falls))
    assert "hypothetical option" not in (out / "NOTICE.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('{ rule = "assumed", ratio = 1.1 }', '{ rule = "realised", window = 12, ratio = 1.1 }',
         "rule"),
        ('currency = "EUR"', 'currency = "USD"', "currency"),
        ("equity_put = 1.0", "equity_hedged = 1.0", "equity_hedged"),
    ],
)  # fmt: skip
def test_future_protection_parameters_are_checked(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, FUTURE, out="bad", kind="future_lab",
                                    replace={old: new}), kinds=KINDS)  # fmt: skip


def test_a_cash_rate_needs_the_cash_block(tmp_path: Path) -> None:
    body = FUTURE.replace(
        'blocks = ["developed_equity", "euro_cash"]', 'blocks = ["developed_equity"]'
    )
    body = body.replace(
        "means = { developed_equity = 0.05, euro_cash = 0.02 }",
        "means = { developed_equity = 0.05 }",
    )
    body = body.replace(
        "volatilities = { developed_equity = 0.16, euro_cash = 0.005 }",
        "volatilities = { developed_equity = 0.16 }",
    )
    body = body.replace("correlation = [[1.0, 0.0], [0.0, 1.0]]", "correlation = [[1.0]]")
    with pytest.raises(ValidationError, match="euro_cash"):
        validate_experiment(_config(tmp_path, body, out="no-cash", kind="future_lab"), kinds=KINDS)
    jst = (
        body.replace('blocks = ["developed_equity"]', 'blocks = ["jst_equity_ita"]')
        .replace("developed_equity", "jst_equity_ita")
        .replace('currency = "EUR"', 'currency = "native"')
    )
    with pytest.raises(ValidationError, match="monthly"):
        validate_experiment(_config(tmp_path, jst, out="jst", kind="future_lab"), kinds=KINDS)


def test_the_first_roll_needs_every_input_from_then_on() -> None:
    nan = math.nan
    ready = (np.array([nan, 0.02, 0.02, 0.02]), np.array([0.2, 0.2, 0.2, 0.2]))
    assert pr.first_date([ready], 4) == 1
    gap = (np.array([nan, 0.02, nan, 0.02]), np.array([0.2, 0.2, 0.2, 0.2]))
    with pytest.raises(ValidationError, match="gap"):
        pr.first_date([gap], 4)


def test_fixed_rates_need_no_cash_block(tmp_path: Path) -> None:
    body = FUTURE.replace(
        'rate = { source = "euro_cash" }', 'rate = { source = "fixed", value = 0.0 }'
    )
    body = body.replace('currency = "EUR"', 'currency = "USD"')
    validate_experiment(_config(tmp_path, body, out="fixed", kind="future_lab"), kinds=KINDS)


def test_a_single_protected_month(tmp_path: Path) -> None:
    plain = _path(_run(tmp_path, PLAIN, out="dates"))
    month = f"{plain.index[1]:%Y-%m-%d}"
    body = TWO.replace("horizons = [1, 3]", f"horizons = [1]\nstart = {month}\nend = {month}")
    out = _run(tmp_path, body, out="one-month")
    table = pd.read_csv(out / "protection.csv", index_col=0)
    assert np.isnan(table["with"].to_numpy()[list(table.index).index("annualised_volatility")])
