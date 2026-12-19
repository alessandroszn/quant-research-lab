"""Kind ``hedging_lab``: delta hedging simulated, with costs (design note 17.7, step 17.7a).

Every number is checked against the library it calls, bit for bit (the same paths from the
same seed and stream); the examples against the note's identity (with the drift equal to the
rate, the mean P&L without costs is the premium less the world's value) and its leading
order; and every refusal of the note's rules.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    GbmWorld,
    Hedge,
    HedgeOutcome,
    HestonParameters,
    HestonWorld,
    OptionType,
    bsm_value,
    contract_seed,
    delta_hedge,
    hedge_times,
    leading_cost,
    leading_width,
    world_paths,
)
from qrlab.experiments import answers, run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS, hedging_lab

ROOT = Path(__file__).parents[3]
GBM = ROOT / "configs" / "experiments" / "example_hedging_lab.toml"
HESTON = ROOT / "configs" / "experiments" / "example_hedging_lab_heston.toml"
FEWER = {"paths = 20000": "paths = 4096"}


def _config(tmp: Path, source: Path, name: str, changes: dict[str, str] | None = None) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in (changes or {}).items():
        assert old in text, old
        text = text.replace(old, new, 1)
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp / name).as_posix()}"' + text[end + 1 :]
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


def _refused(tmp: Path, match: str, changes: dict[str, str], source: Path = GBM) -> None:
    with pytest.raises(ValidationError, match=match):
        validate_experiment(_config(tmp, source, "refused", changes), kinds=KINDS)


@pytest.fixture(scope="module")
def gbm(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("hedging"), GBM, "gbm", FEWER))


@pytest.fixture(scope="module")
def heston_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("hedging"), HESTON, "heston", FEWER))


def _library(world: GbmWorld | HestonWorld, volatility: float, every: int, cost: float,
             premium: float, paths: int = 4096, seed: int = 177) -> Any:  # fmt: skip
    times = hedge_times(1.0, 252)
    rng = np.random.default_rng(contract_seed(seed, "world"))
    spots = world_paths(world, spot=100.0, times=times, dividend_yield=0.0, paths=paths, rng=rng)
    hedge = Hedge(OptionType.CALL, 100.0, rate=0.02, dividend_yield=0.0, premium=premium,
                  volatility=volatility, every=every, cost=cost)  # fmt: skip
    return delta_hedge(spots, times, hedge)


def _premium(volatility: float) -> float:
    return bsm_value(OptionType.CALL, spot=100.0, strike=100.0, time=1.0, rate=0.02,
                     dividend_yield=0.0, volatility=volatility).price  # fmt: skip


# --- the GBM example ------------------------------------------------------------------------


def test_every_row_is_the_library_bit_for_bit(gbm: tuple[Path, dict[str, Any]]) -> None:
    frontier = _csv(gbm[0], "frontier")
    world = GbmWorld(drift=0.02, volatility=0.25)
    for volatility in (0.20, 0.25):
        rows = frontier[frontier["hedge_volatility"] == volatility]
        assert list(rows.index) == [4, 12, 51, 252]
        for rebalances, row in rows.iterrows():
            out = _library(world, volatility, int(row["every_days"]), 0.0005, _premium(0.20))
            assert out.rebalances == rebalances
            assert float(row["mean_pnl"]) == pytest.approx(float(out.pnl.mean()), abs=1e-12)
            assert float(row["sd_pnl"]) == pytest.approx(float(out.pnl.std(ddof=1)), abs=1e-12)
            assert float(row["p5"]) == pytest.approx(float(np.percentile(out.pnl, 5)), abs=1e-12)
            assert float(row["mean_cost"]) == pytest.approx(float(out.costs.mean()), abs=1e-12)
            worst = np.sort(out.pnl)[: math.ceil(0.05 * out.pnl.size)].mean()
            assert float(row["expected_shortfall_5"]) == pytest.approx(float(worst), abs=1e-12)


def test_the_leading_order_only_where_it_applies(gbm: tuple[Path, dict[str, Any]]) -> None:
    frontier = _csv(gbm[0], "frontier")
    wrong = frontier[frontier["hedge_volatility"] == 0.20]
    assert wrong["leading_sd"].isna().all()
    assert wrong["leading_cost"].isna().all()
    right = frontier[frontier["hedge_volatility"] == 0.25]
    daily = {str(name): float(right[name].loc[252]) for name in right.columns if name != "hedge"}
    common = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.02, "dividend_yield": 0.0,
              "volatility": 0.25, "drift": 0.02, "step": 1 / 252}  # fmt: skip
    assert daily["leading_sd"] == pytest.approx(
        leading_width(OptionType.CALL, **common), abs=1e-12)  # fmt: skip
    assert daily["leading_cost"] == pytest.approx(
        leading_cost(OptionType.CALL, cost=0.0005, **common), abs=1e-12)  # fmt: skip
    # the simulation is near its leading order at a day, and hedging at the world's
    # volatility is narrower than at the implied one
    assert daily["sd_pnl"] == pytest.approx(daily["leading_sd"], rel=0.05)
    assert daily["mean_cost"] == pytest.approx(daily["leading_cost"], rel=0.02)
    assert daily["sd_pnl"] < 0.6 * float(wrong["sd_pnl"].loc[252])


def test_the_identity_and_the_costs_pass(gbm: tuple[Path, dict[str, Any]]) -> None:
    out, record = gbm
    checks = _csv(out, "checks")
    assert len(checks) == 16
    assert checks["passed"].astype(bool).all()
    gap = _premium(0.20) - _premium(0.25)
    identity = checks[checks["check"].str.startswith("mean P&L")]
    assert np.allclose(identity["second_route"], gap, atol=1e-12)
    assert record["scalars"]["checks_failed"]["value"] == 0
    assert record["scalars"]["premium"]["value"] == pytest.approx(_premium(0.20), abs=1e-12)
    assert record["scalars"]["world_value"]["value"] == pytest.approx(_premium(0.25), abs=1e-12)


def test_the_distribution_shares_its_bins(gbm: tuple[Path, dict[str, Any]]) -> None:
    distribution = _csv(gbm[0], "distribution")
    series = distribution["series"].unique()
    assert len(series) == 8
    bins = [tuple(distribution[distribution["series"] == name].index) for name in series]
    assert all(b == bins[0] for b in bins)
    assert len(bins[0]) == 100
    width = bins[0][1] - bins[0][0]
    for name in series:
        mass = float(distribution.loc[distribution["series"] == name, "density"].sum() * width)
        assert 0.9 < mass <= 1.0 + 1e-12  # the rest lies outside the shared range


def test_the_example_is_labelled_and_answers(gbm: tuple[Path, dict[str, Any]]) -> None:
    out, record = gbm
    assert_labelled(record, out)
    sentence = answer(out)
    assert sentence is not None
    assert "hedged every day" in sentence.en
    assert "coperta ogni giorno" in sentence.it
    assert "not a trading result" in record["notice"]


# --- the Heston example ---------------------------------------------------------------------


def test_the_heston_world_is_the_library_and_its_value_is_checked(
    heston_run: tuple[Path, dict[str, Any]],
) -> None:
    out, record = heston_run
    params = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
    frontier = _csv(out, "frontier")
    premium = _premium(0.185161)
    for rebalances, row in frontier.iterrows():
        lib = _library(HestonWorld(drift=0.02, parameters=params), 0.185161,
                       int(row["every_days"]), 0.0, premium)  # fmt: skip
        assert lib.rebalances == rebalances
        assert float(row["sd_pnl"]) == pytest.approx(float(lib.pnl.std(ddof=1)), abs=1e-12)
    assert frontier["leading_sd"].isna().all()
    checks = _csv(out, "checks")
    assert checks["passed"].astype(bool).all()
    lewis = checks[checks["check"].str.contains("Lewis")]
    assert len(lewis) == 1
    assert record["scalars"]["world_value"]["value"] == pytest.approx(8.335791493758897, abs=1e-9)
    # the width stops falling: from a week to a day it falls by less than a tenth
    assert float(frontier["sd_pnl"].loc[252]) > 0.9 * float(frontier["sd_pnl"].loc[51])
    assert_labelled(record, out)


# --- variations and refusals ----------------------------------------------------------------


def test_a_drift_above_the_rate_leaves_the_identity_unchecked(tmp_path: Path) -> None:
    changes = {**FEWER, "drift = 0.02": "drift = 0.07",
               "rebalance_every = [63, 21, 5, 1]": "rebalance_every = [21, 5]"}  # fmt: skip
    config = _config(tmp_path, GBM, "drift", changes)
    out, record = _run(config)
    checks = _csv(out, "checks")
    identity = checks[checks["check"].str.startswith("mean P&L")]
    assert identity["passed"].isna().all()
    assert identity["note"].str.contains("drift differs").all()
    assert record["scalars"]["checks_passed"]["value"] == 4  # the costs' checks


def test_the_buyer_mirrors_the_seller(tmp_path: Path) -> None:
    changes = {**FEWER, 'position = "short"': 'position = "long"',
               "rebalance_every = [63, 21, 5, 1]": "rebalance_every = [5]",
               "hedge_volatilities = [0.20, 0.25]": "hedge_volatilities = [0.25]"}  # fmt: skip
    config = _config(tmp_path, GBM, "long", changes)
    out, _ = _run(config)
    row = _csv(out, "frontier").iloc[0]
    world = GbmWorld(drift=0.02, volatility=0.25)
    short = _library(world, 0.25, 5, 0.0, _premium(0.20))
    paid = _library(world, 0.25, 5, 0.0005, _premium(0.20))
    assert float(row["mean_pnl"]) == pytest.approx(
        float((-short.pnl - paid.costs).mean()), abs=1e-10)  # fmt: skip
    checks = _csv(out, "checks")
    assert checks["passed"].astype(bool).all()


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("rebalance_every = [63, 21, 5, 1]", "rebalance_every = [0]", "whole numbers of days"),
        ("rebalance_every = [63, 21, 5, 1]", "rebalance_every = [300]", "above the 252 days"),
        ("rebalance_every = [63, 21, 5, 1]", "rebalance_every = [126, 127]", "same number"),
        ("hedge_volatilities = [0.20, 0.25]", "hedge_volatilities = [0.2, 0.2]", "twice"),
        ("hedge_volatilities = [0.20, 0.25]", "hedge_volatilities = []", "non-empty"),
        ("hedge_volatilities = [0.20, 0.25]", "hedge_volatilities = [0.2, -0.1]", "above zero"),
        ("strike = 100\n", "strike = -5\n", "contract: strike"),
        ("implied_volatility = 0.20", "implied_volatility = 0.0", "above zero"),
        ("paths = 20000", "paths = 40000", "above the limit"),
        ("paths = 20000", "paths = 100", "paths"),
        ("proportional_cost = 0.0005", "proportional_cost = 1.5", "below 1"),
        ("expiry = 2027-12-31", "expiry = 2026-06-30", "after the valuation date"),
        ('position = "short"', 'position = "flat"', "position"),
        ('model = "gbm"', 'model = "bates"', "model"),
        ("volatility = 0.25\n", 'volatility = 0.25\nscheme = "qe_m"\n', "unknown"),
        ("strike = 100\n", 'strike = 100\nstyle = "american"\n', "unknown"),
    ],
)
def test_refusals(tmp_path: Path, old: str, new: str, match: str) -> None:
    _refused(tmp_path, match, {old: new})


def test_a_heston_world_needs_its_parameters(tmp_path: Path) -> None:
    text = HESTON.read_text(encoding="utf-8")
    start = text.index("[parameters.world.heston]")
    end = text.index("[output]")
    trimmed = tmp_path / "trimmed.toml"
    trimmed.write_text(text[:start] + text[end:], encoding="utf-8")
    _refused(tmp_path, "heston", {}, source=trimmed)


def test_the_world_must_be_a_table(tmp_path: Path) -> None:
    changes = {
        '[parameters.world]\nmodel = "gbm"\ndrift = 0.02\nvolatility = 0.25\n': "",
        "paths = 20000\n": 'paths = 20000\nworld = "gbm"\n',
    }
    _refused(tmp_path, "world must be a table", changes)


def test_the_distribution_of_a_constant_pnl_still_has_bins() -> None:
    same = np.full(2_000, 1.5)
    outcome = HedgeOutcome(pnl=same, costs=np.zeros(2_000), turnover=np.zeros(2_000),
                           rebalances=4)  # fmt: skip
    table = hedging_lab._distribution([hedging_lab._Run(0.2, 5, outcome, outcome)])
    assert len(table) == 100
    width = float(table.index[1] - table.index[0])
    assert float(table["density"].sum()) * width == pytest.approx(1.0)
    assert table.index[0] < 1.5 < table.index[-1]


def test_a_failed_check_is_named_in_the_notice(tmp_path: Path) -> None:
    config = _config(tmp_path, GBM, "notice")
    _, _, parameters = validate_experiment(config, kinds=KINDS)
    assert "2 checks failed" in hedging_lab._notice(parameters, 2, 16)  # type: ignore[arg-type]
    assert "16 of 16 checks pass" in hedging_lab._notice(parameters, 0, 16)  # type: ignore[arg-type]


def test_the_answer_without_a_run_or_with_failed_checks() -> None:
    def record(**scalars: float) -> dict[str, Any]:
        return {"scalars": {k: {"value": v, "tag": "descriptive"} for k, v in scalars.items()}}

    full = {"premium": 8.9, "finest_every_days": 5.0, "finest_sd_pnl": 1.2,
            "finest_mean_cost": 0.0, "checks_failed": 2.0}  # fmt: skip
    english = answers._hedging_lab(record(**full), Path("."), answers.SentenceWriter("en"))
    italian = answers._hedging_lab(record(**full), Path("."), answers.SentenceWriter("it"))
    assert english is not None
    assert italian is not None
    assert "every 5 days" in english
    assert "2 checks fail" in english
    assert "costs" not in english
    assert "ogni 5 giorni" in italian
    assert "2 controlli falliscono" in italian
    del full["premium"]
    assert answers._hedging_lab(record(**full), Path("."), answers.SentenceWriter("en")) is None


def test_the_run_needs_a_seed(tmp_path: Path) -> None:
    _refused(tmp_path, "seed", {"seed = 177\n": ""})
