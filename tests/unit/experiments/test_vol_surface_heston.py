"""Kind ``vol_surface`` with Heston on the same quotes (design note 17.6, step 17.6c).

Every Heston number is checked against the library it calls, bit for bit: the calibration
from the same starts, the model's volatility at each quote, each contract's value by COS or
on paths with its seed, and each redraw recalibrated from the best fit on its own seed. The
example's best fit is the note's example 7 moved by the quotes' noise; the redraws must
bracket it, and the starts must agree. The tables without ``[parameters.heston]`` are those
of 17.5, unchanged.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    HestonQuotes,
    Market,
    OptionContract,
    OptionType,
    calibrate_heston,
    heston_cos,
    heston_model_volatility,
    heston_monte_carlo,
    heston_starts,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_vol_surface_heston.toml"
PLAIN = ROOT / "configs" / "experiments" / "example_vol_surface.toml"
NAMES = ("v0", "kappa", "theta", "sigma", "rho")
FEWER = {
    "redraws = 50": "redraws = 3",
    "paths = 20000": "paths = 4096",
    "\nsteps = 100": "\nsteps = 20",  # the line's start: not time_steps
}


def _config(tmp: Path, source: Path, name: str, **replace_: str) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in replace_.items():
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


def _parameters(row: pd.Series) -> HestonParameters:
    return HestonParameters(**{name: float(row[name]) for name in NAMES})


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("heston"), EXAMPLE, "surface", **FEWER))


def _quotes(out: Path) -> tuple[HestonQuotes, pd.DataFrame]:
    fit, forwards = _csv(out, "heston_fit"), _csv(out, "forwards")
    carry = forwards.set_index("expiry")
    quotes = HestonQuotes(time=fit["time"].to_numpy(),
                          forward=carry.loc[fit["expiry"], "forward"].to_numpy(),
                          discount=carry.loc[fit["expiry"], "discount"].to_numpy(),
                          strike=fit["strike"].to_numpy(),
                          volatility=fit["quote_volatility"].to_numpy())  # fmt: skip
    return quotes, fit


# --- the calibration --------------------------------------------------------------------------


def test_the_quotes_are_the_surfaces(run: tuple[Path, dict[str, Any]]) -> None:
    out = run[0]
    fit, used = _csv(out, "heston_fit"), _csv(out, "quotes")
    used = used[used["used"].astype(bool)]
    assert len(fit) == len(used) == 40
    np.testing.assert_allclose(fit["strike"], used["strike"], rtol=1e-15)
    np.testing.assert_allclose(fit["quote_volatility"], used["mid_volatility"], rtol=1e-12)
    np.testing.assert_allclose(fit["bid_volatility"], used["bid_volatility"], rtol=1e-15)
    assert list(fit["type"]) == list(used["type"])  # the out-of-the-money option each time


def test_the_fit_is_the_librarys(run: tuple[Path, dict[str, Any]]) -> None:
    out = run[0]
    quotes, fit = _quotes(out)
    expected = calibrate_heston(quotes, heston_starts(4, float(np.mean(quotes.volatility**2))))
    summary = _csv(out, "heston").iloc[0]
    for name in NAMES:
        assert summary[name] == pytest.approx(getattr(expected.parameters, name), rel=1e-12)
    assert summary["rmse_points"] == pytest.approx(100 * expected.rmse, rel=1e-12)
    assert summary["condition_number"] == pytest.approx(expected.condition_number, rel=1e-8)
    model = heston_model_volatility(quotes, expected.parameters)
    np.testing.assert_allclose(fit["model_volatility"], model, rtol=1e-12)
    np.testing.assert_allclose(fit["error_points"], 100 * (model - quotes.volatility), atol=1e-12)


def test_the_fit_is_example_seven_moved_by_the_noise(run: tuple[Path, dict[str, Any]]) -> None:
    """The note's example 7 has no noise; the example's 0.2 points move it a little."""
    summary = _csv(run[0], "heston").iloc[0]
    for name, noiseless, width in (("v0", 0.05337, 0.002), ("kappa", 3.088, 0.5),
                                   ("theta", 0.04889, 0.002), ("sigma", 0.7845, 0.06),
                                   ("rho", -0.6482, 0.02)):  # fmt: skip
        assert abs(summary[name] - noiseless) < width, name
    assert 0.43 < summary["rmse_points"] < 0.5  # 0.43 without noise
    assert summary["feller_gap"] < 0
    assert 3e5 < summary["condition_number"] < 6e5
    fit = _csv(run[0], "heston_fit")
    known = fit["inside_spread"].dropna().astype(bool)
    assert summary["inside_spread"] == pytest.approx(known.mean(), rel=1e-15)
    assert summary["quotes"] == 40
    assert summary["starts"] == 4
    assert summary["redraws"] == 3


def test_every_start_reaches_the_best_fit(run: tuple[Path, dict[str, Any]]) -> None:
    table = _csv(run[0], "heston_stability")
    starts = table[table["part"] == "start"]
    best = _csv(run[0], "heston").iloc[0]
    assert list(starts["row"]) == ["start 1", "start 2", "start 3", "start 4"]
    for _, row in starts.iterrows():
        assert row["rmse_points"] == pytest.approx(best["rmse_points"], abs=1e-8)
        assert abs(row["kappa"] - best["kappa"]) < 1e-3
    first = heston_starts(1, 0.04)[0]
    assert starts.iloc[0]["start_kappa"] == first.kappa
    assert starts.iloc[0]["start_rho"] == first.rho


def test_the_redraws_are_recalibrated_on_their_seeds(run: tuple[Path, dict[str, Any]]) -> None:
    out = run[0]
    quotes, fit = _quotes(out)
    best = _parameters(_csv(out, "heston").iloc[0])
    bid, ask = fit["bid_volatility"].to_numpy(), fit["ask_volatility"].to_numpy()
    redrawn = []
    for r in range(3):
        u = np.random.default_rng([7, 2, r]).uniform(size=len(quotes))
        again = HestonQuotes(quotes.time, quotes.forward, quotes.discount, quotes.strike,
                             bid + u * (ask - bid))  # fmt: skip
        redrawn.append(calibrate_heston(again, (best,)).parameters)
    table = _csv(out, "heston_stability")
    percentiles = table[table["part"] == "redraws"].set_index("row")
    assert list(percentiles.index) == ["p5", "p50", "p95"]
    for name in NAMES:
        values = [getattr(p, name) for p in redrawn]
        for q in (5, 50, 95):
            assert percentiles.loc[f"p{q}", name] == pytest.approx(np.percentile(values, q),
                                                                   rel=1e-10)  # fmt: skip
    assert percentiles["evaluations"].isna().all()
    each = table[table["part"] == "redraw"].set_index("row")
    assert list(each.index) == ["redraw 1", "redraw 2", "redraw 3"]
    for r, parameters in enumerate(redrawn, start=1):
        for name in NAMES:
            assert each.loc[f"redraw {r}", name] == pytest.approx(getattr(parameters, name),
                                                                 rel=1e-10)  # fmt: skip
    assert (each["evaluations"] > 0).all()


# --- the contracts under both models ----------------------------------------------------------


def test_the_contracts_values_are_the_librarys(run: tuple[Path, dict[str, Any]]) -> None:
    out = run[0]
    prices = _csv(out, "prices").set_index("contract")
    best = _parameters(_csv(out, "heston").iloc[0])
    forwards = _csv(out, "forwards").set_index("expiry")
    t, forward, discount = (float(forwards[c].loc["2027-01-02"])
                            for c in ("time", "forward", "discount"))  # fmt: skip
    cos = heston_cos(OptionType.CALL, forward=forward, strikes=[100.0], time=t, discount=discount,
                     parameters=best).price[0]  # fmt: skip
    assert prices.loc["call_100", "heston_value"] == pytest.approx(cos, rel=1e-12)
    assert prices.loc["call_100", "heston_method"] == "COS"
    assert math.isnan(float(prices["heston_standard_error"].loc["call_100"]))
    rate = -math.log(discount) / t
    market = Market(date(2026, 1, 2), 100.0, 0.2,
                    FlatRate(rate), DividendYield(rate - math.log(forward / 100.0) / t),
                    DayCount.ACT_365F)  # fmt: skip
    for index, (name, kind, level) in enumerate((("down_and_out", BarrierKind.DOWN_AND_OUT, 85.0),
                                                 ("up_and_out_120", BarrierKind.UP_AND_OUT,
                                                  120.0)), start=1):  # fmt: skip
        contract = OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 100.0,
                                  date(2027, 1, 2), "x", "EUR",
                                  Barrier(kind, level))  # fmt: skip
        found = heston_monte_carlo(contract, market, best, scheme="qe_m", steps=20, paths=4096,
                                   antithetic=True, control_variate=True,
                                   seed=np.random.SeedSequence([7, 3, index]))  # fmt: skip
        assert prices.loc[name, "heston_value"] == pytest.approx(found.price.value, rel=1e-12)
        assert prices.loc[name, "heston_standard_error"] == pytest.approx(
            found.price.standard_error, rel=1e-12)  # fmt: skip
        assert prices.loc[name, "heston_bias"] == pytest.approx(found.bias.value, rel=1e-10)
    gap = prices["heston_value"] - prices["local_volatility_value"]
    np.testing.assert_allclose(prices["model_gap"], gap, rtol=1e-15)
    assert run[1]["scalars"]["heston_largest_gap"]["value"] == pytest.approx(gap.abs().max())


def test_the_up_and_out_call_is_where_the_models_part(run: tuple[Path, dict[str, Any]]) -> None:
    """Two models on the same quotes: close on the vanilla, far apart on the reverse barrier."""
    prices = _csv(run[0], "prices").set_index("contract")
    assert abs(float(prices["model_gap"].loc["call_100"])) < 0.1
    up = prices.loc["up_and_out_120"]
    assert up["model_gap"] > 0.4  # +0.75 at full size, 39 % of the local volatility value
    assert up["model_gap"] > 5 * up["heston_standard_error"]  # 8.6 here, on 4,096 paths
    assert up["heston_p5"] <= up["heston_p50"] <= up["heston_p95"]
    assert up["heston_p95"] < up["local_volatility_value"] + up["model_gap"] + 0.3


def test_the_run_says_what_it_did(run: tuple[Path, dict[str, Any]]) -> None:
    out, record = run
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Heston is calibrated to the same quotes" in notice
    assert "A fitted kappa is not a measured speed of mean reversion." in notice
    assert notice.rstrip().endswith("not investment advice.")
    assert record["scalars"]["heston_rmse_points"]["value"] == pytest.approx(
        _csv(out, "heston").iloc[0]["rmse_points"])  # fmt: skip
    assert_labelled(record, out)
    found = answer(out)
    assert found is not None
    assert "Heston fits the same quotes with an error of" in found.en
    assert "the two models differ by up to" in found.en
    assert "Heston si adatta alle stesse quotazioni" in found.it


def test_without_contracts_heston_is_still_fitted(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    start = text.index("[[parameters.contracts]]")
    end = text.index("[output]")
    source = tmp_path / "bare.toml"
    source.write_text(text[:start] + text[end:], encoding="utf-8")
    out, record = _run(_config(tmp_path, source, "bare", **FEWER))
    assert not (out / "prices.csv").exists()
    assert (out / "heston.csv").exists()
    assert "heston_largest_gap" not in record["scalars"]
    found = answer(out)
    assert found is not None
    assert found.en.endswith("volatility points.")
    assert found.it.endswith("punti di volatilità.")


def test_a_contract_heston_cannot_value_gives_its_reason(tmp_path: Path) -> None:
    out, record = _run(_config(tmp_path, EXAMPLE, "reasons", **FEWER, **{
        "level = 120 }": "level = 120 }\n\n[[parameters.contracts]]\nname = \"late\"\n"
                         "type = \"call\"\nstrike = 100\nexpiry = 2029-01-02\n"}))  # fmt: skip
    prices = _csv(out, "prices").set_index("contract")
    assert prices.loc["late", "heston_reason"] == "the expiry is beyond the surface's last"
    assert math.isnan(float(prices["heston_value"].loc["late"]))
    assert record["scalars"]["heston_largest_gap"]["value"] > 0.4


def test_a_knocked_barrier_gives_its_reason(tmp_path: Path) -> None:
    out, _ = _run(
        _config(tmp_path, EXAMPLE, "knocked", **FEWER, **{"level = 120 }": "level = 99 }"})
    )
    prices = _csv(out, "prices").set_index("contract")
    assert "knocked" in str(prices["heston_reason"].loc["up_and_out_120"])
    assert all(math.isnan(float(prices[f"heston_p{q}"].loc["up_and_out_120"])) for q in (5, 50, 95))


def test_without_heston_the_tables_are_17_5s(tmp_path: Path) -> None:
    out, record = _run(_config(tmp_path, PLAIN, "plain"))
    assert not (out / "heston.csv").exists()
    assert "heston_value" not in _csv(out, "prices").columns
    assert not any(name.startswith("heston") for name in record["scalars"])
    assert "Heston" not in (out / "NOTICE.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("old", "new", "words"),
    [
        ("starts = 4 ", "starts = 9 ", "starts must be a whole number from 1 to 8"),
        ("redraws = 50 ", "redraws = 1 ", "redraws"),
        ("paths = 20000 ", "paths = 20001 ", "paths and steps must be even"),
        ("\nsteps = 100", "\nsteps = 101", "paths and steps must be even"),
        ("\nsteps = 100", "\n", "missing"),
    ],
)
def test_bad_heston_settings_are_refused(tmp_path: Path, old: str, new: str, words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        validate_experiment(_config(tmp_path, EXAMPLE, "bad", **{old: new}), kinds=KINDS)


def test_no_gap_is_said_when_no_contract_has_both_values(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    start = text.index("[[parameters.contracts]]")
    end = text.index("[output]")
    late = '[[parameters.contracts]]\nname = "late"\ntype = "call"\nstrike = 100\n'
    source = tmp_path / "late.toml"
    source.write_text(
        text[:start] + late + "expiry = 2029-01-02\n\n" + text[end:], encoding="utf-8"
    )
    out, record = _run(_config(tmp_path, source, "late", **FEWER))
    assert _csv(out, "prices")["model_gap"].isna().all()
    assert "heston_largest_gap" not in record["scalars"]
