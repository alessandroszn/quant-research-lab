"""Kind ``shock_lab`` end to end on its example, and its refusals (design note 14.5a)."""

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
NAME = "example_shock_lab.toml"


def _localise(tmp: Path, **replace: str) -> Path:
    """Copy the example into ``tmp`` with a temporary output folder and the given changes."""
    text = (CONFIGS / NAME).read_text(encoding="utf-8")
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


def test_the_example(tmp_path: Path) -> None:
    result = run_experiment(_localise(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    for table in ("shocks", "contributions", "coverage"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "descriptive"
    frame = pd.read_csv(out / "shocks.csv", index_col=0)
    shocks = frame.set_index(["candidate", "shock"]).to_dict("index")
    # By hand: 0.6 * ((1 - 0.30)(1 - 0.10) - 1) + 0.4 * (exp(-0.2) - 1) = -0.2945077.
    row = shocks[("balanced", "all_together")]
    assert row["nominal_return"] == pytest.approx(-0.2945076988, abs=1e-10)
    assert row["real_return"] == pytest.approx(-0.3467663877, abs=1e-10)
    assert row["value_change"] == pytest.approx(-29450.76988, abs=1e-5)
    assert row["real_value_change"] == pytest.approx(-34676.63877, abs=1e-5)
    # cautious under rates_up: 0.3 * (exp(-0.04) - 1) + 0.2 * (exp(-0.2) - 1) = -0.0480170.
    cautious = shocks[("cautious", "rates_up")]
    assert cautious["nominal_return"] == pytest.approx(-0.0480170176, abs=1e-10)
    assert math.isnan(cautious["real_return"])  # no inflation in this shock
    assert math.isnan(cautious["real_value_change"])
    # Each candidate's contributions add up to its return, shock by shock.
    parts = pd.read_csv(out / "contributions.csv", index_col=0)
    sums = parts.groupby(["candidate", "shock"])["contribution"].sum()
    for key, total in sums.items():
        assert total == pytest.approx(shocks[key]["nominal_return"], abs=1e-12)
    # Weights are the candidate's, zero for the blocks it does not hold.
    held = parts[(parts["candidate"] == "balanced") & (parts["shock"] == "rates_up")]
    assert held.set_index("block")["weight"].to_dict() == {
        "developed_equity": 0.6, "euro_gov_2y": 0.0, "euro_gov_10y": 0.4, "euro_cash": 0.0
    }  # fmt: skip
    # Coverage: every block of every shock, and the cash block is never shocked here.
    coverage = pd.read_csv(out / "coverage.csv", index_col=0, keep_default_na=False)
    assert len(coverage) == 5 * 4
    cash = coverage[coverage["block"] == "euro_cash"]
    assert not cash["shocked"].any()
    everything = coverage[coverage["shock"] == "all_together"].set_index("block")["rules"]
    assert everything.to_dict() == {
        "developed_equity": "equity, currency", "euro_gov_2y": "rates",
        "euro_gov_10y": "rates", "euro_cash": "",
    }  # fmt: skip
    assert record["scalars"]["shocks"]["value"] == 5.0
    # Unshocked cases: 3 + 2 + 3 + 4 + 1 = 13 (inflation alone moves no block).
    assert record["scalars"]["unshocked_block_cases"]["value"] == 13.0
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "not probabilities" in notice
    assert "Values in EUR" in notice


def test_native_currency_and_jst_blocks(tmp_path: Path) -> None:
    # No data are read: annual JST blocks may be shocked, here in their own currency.
    path = _localise(
        tmp_path,
        **{
            '["developed_equity", "euro_gov_2y", "euro_gov_10y", "euro_cash"]': (
                '["jst_equity_ita", "jst_bonds_ita"]'
            ),
            'currency = "EUR"': 'currency = "native"',
            "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }": (
                "balanced = { jst_equity_ita = 0.6, jst_bonds_ita = 0.4 }"
            ),
            "cautious = { developed_equity = 0.3, euro_gov_2y = 0.3, euro_gov_10y = 0.2, "
            "euro_cash = 0.2 }\n": "",
            "dollar_down = { currencies = { USD = -0.10 } }\n": "",
            ", currencies = { USD = -0.10 }": "",
        },
    )
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    coverage = pd.read_csv(out / "coverage.csv", index_col=0, keep_default_na=False)
    bond = coverage[(coverage["shock"] == "rates_up") & (coverage["block"] == "jst_bonds_ita")]
    assert bond["note"].tolist() == ["rates not applied: the block's maturity is not known"]
    assert "Values in EUR" in (out / "NOTICE.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"value = 100000": "value = 0"}, "value must be positive"),
        ({'currency = "EUR"': 'currency = "native"'}, r"published in \['EUR', 'USD'\]"),
        ({'currency = "EUR"': 'currency = "eur"'}, "currency must be an ISO code"),
        (
            {
                'blocks = ["developed_equity", "euro_gov_2y", "euro_gov_10y", "euro_cash"]': (
                    'blocks = ["developed_equity", "developed_equity"]'
                )
            },
            "listed twice",
        ),
        (
            {
                'blocks = ["developed_equity", "euro_gov_2y", "euro_gov_10y", "euro_cash"]': (
                    "blocks = []"
                )
            },
            "non-empty unless own_series are given",
        ),
        ({"equities_down = { equity = -0.30 }": "equities_down = 3"}, "must be a table"),
        ({"equities_down = { equity = -0.30 }": "equities_down = {}"}, "at least one rule"),
        (
            {"equities_down = { equity = -0.30 }": "equities_down = { equities = -0.30 }"},
            "equities",
        ),
        (
            {"dollar_down = { currencies = { USD = -0.10 } }": "dollar_down = { currencies = 1 }"},
            r"shocks.dollar_down.currencies must be a table",
        ),
        (
            {"rates_up = { rates_bp = 200 }": "rates_up = { blocks = { us_equity = -0.2 } }"},
            r"blocks not chosen \['us_equity'\]",
        ),
        (
            {
                "dollar_down = { currencies = { USD = -0.10 } }": (
                    "dollar_down = { currencies = { GBP = -0.10 } }"
                )
            },
            r"no block is published in \['GBP'\]",
        ),
    ],
)
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(tmp_path, **replace), kinds=KINDS)


def test_shocks_must_be_a_table(tmp_path: Path) -> None:
    text = (CONFIGS / NAME).read_text(encoding="utf-8")
    start = text.index("[parameters.shocks]")
    end = text.index("[output]")
    path = tmp_path / NAME
    path.write_text(
        text[:start].replace("value = 100000", "value = 100000\nshocks = []") + text[end:],
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="shocks must be a table"):
        validate_experiment(path, kinds=KINDS)


# ------------------------------------------------------------------------------ 16.5
STRESS = "example_shock_lab_stress.toml"


def _stress(tmp: Path, **replace: str) -> Path:
    """Copy the stress example with absolute inputs, a temporary output and the changes."""
    text = (CONFIGS / STRESS).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    raw = tomllib.loads(text)
    text = text.replace(
        f'directory = "{raw["output"]["directory"]}"', f'directory = "{(tmp / "out").as_posix()}"'
    )
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / STRESS
    path.write_text(text, encoding="utf-8")
    return path


def _window() -> pd.DataFrame:
    """Return the example's window of block returns, read as the kind reads it."""
    from datetime import date

    from qrlab.blocks import block_returns, needed_datasets
    from qrlab.experiments.kinds import _blocks as b

    blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
    files = {
        "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
        "eurofxref-hist": "eurofxref-hist.zip",
        "eonia": "eonia.csv",
        "estr": "estr.csv",
        "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
        "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
    }
    folder = ROOT / "examples" / "data" / "blocks"
    needed = needed_datasets(blocks, currency="EUR", real=False)
    data = {d: b.load(folder / files[d], d) for d in needed}
    history = block_returns(blocks, data, currency="EUR", real=False,
                            start=date(2015, 1, 1), end=date(2021, 12, 31))  # fmt: skip
    return history.returns


def test_shocks_that_spread_and_the_reverse_tests(tmp_path: Path) -> None:
    from qrlab.lab import propagate, reverse_stress

    result = run_experiment(_stress(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    for table in ("shocks", "contributions", "coverage", "propagated", "reverse",
                  "reverse_moves"):  # fmt: skip
        assert record["outputs"][f"{table}.csv"]["tag"] == "in_sample"
    window = _window()
    # The propagated moves are the library's on the same window.
    spread = pd.read_csv(out / "propagated.csv")
    bonds = spread[
        (spread["shock"] == "equities_down_spread") & (spread["block"] == "euro_gov_10y")
    ]
    expected = propagate(window, {"developed_equity": -0.30}, ["euro_gov_10y", "euro_cash"])
    assert float(bonds["move"].iloc[0]) == pytest.approx(float(expected["move"]["euro_gov_10y"]))
    assert float(bonds["std_error"].iloc[0]) == pytest.approx(
        float(expected["std_error"]["euro_gov_10y"])
    )
    assert set(spread["window"]) == {"2015-01 to 2021-12"}
    # The candidate's return uses them, and the plain shock is unchanged.
    shocks = pd.read_csv(out / "shocks.csv")
    plain = shocks[(shocks["candidate"] == "balanced") & (shocks["shock"] == "equities_down")]
    assert float(plain["nominal_return"].iloc[0]) == pytest.approx(0.6 * -0.30)
    spread_row = shocks[(shocks["candidate"] == "balanced")
                        & (shocks["shock"] == "equities_down_spread")]  # fmt: skip
    move = float(expected["move"]["euro_gov_10y"])
    assert float(spread_row["nominal_return"].iloc[0]) == pytest.approx(0.6 * -0.30 + 0.4 * move)
    coverage = pd.read_csv(out / "coverage.csv")
    spread_cover = coverage[coverage["shock"] == "equities_down_spread"].set_index("block")
    assert spread_cover.loc["euro_gov_10y", "rules"] == "propagated"
    assert bool(spread_cover.loc["euro_gov_10y", "shocked"])
    plain_cover = coverage[coverage["shock"] == "equities_down"].set_index("block")
    assert not bool(plain_cover.loc["euro_gov_10y", "shocked"])  # not asked to spread
    # The reverse tests are the library's, and their contributions add up to the loss.
    reverse = pd.read_csv(out / "reverse.csv")
    assert len(reverse) == 4  # two candidates, two losses
    weights = pd.Series({"developed_equity": 0.6, "euro_gov_10y": 0.4})
    direct = reverse_stress(window, weights, loss=0.25, horizon=12)
    row = reverse[(reverse["candidate"] == "balanced") & (reverse["loss"] == 0.25)]
    assert float(row["distance"].iloc[0]) == pytest.approx(direct.distance)
    assert int(row["stretches"].iloc[0]) == 84 - 12 + 1
    moves = pd.read_csv(out / "reverse_moves.csv")
    part = moves[(moves["candidate"] == "cautious") & (moves["loss"] == 0.10)]
    assert float(part["contribution"].sum()) == pytest.approx(-0.10, abs=1e-9)
    scalars = record["scalars"]
    assert scalars["balanced_reverse_distance"]["value"] == pytest.approx(direct.distance)
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "spread to the blocks they do not touch through betas estimated" in notice
    assert "most likely move behind each stated loss under a normal model" in notice


def test_a_shock_with_nothing_to_spread(tmp_path: Path) -> None:
    config = _stress(
        tmp_path,
        **{'rates_up_spread = { rates_bp = 200, propagate = true }':
           'rates_up_spread = { rates_bp = 200, propagate = true }\n'
           'everything = { blocks = { developed_equity = -0.3, euro_gov_10y = 0.01, '
           'euro_cash = 0.0 }, propagate = true }\n'
           'nothing = { inflation = 0.05, propagate = true }'},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    coverage = pd.read_csv(tmp_path / "out" / "coverage.csv")
    every = coverage[coverage["shock"] == "everything"]
    assert every["note"].str.contains("touches every block: nothing to propagate to").all()
    none = coverage[coverage["shock"] == "nothing"]
    assert none["note"].str.contains("touches no block: nothing to propagate from").all()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("losses = [0.10, 0.25]", "losses = [0.10, 1.25]", "strictly between 0 and 1"),
        ("losses = [0.10, 0.25]", "losses = []", "non-empty list"),
        ("horizon_periods = 12", "horizon_periods = 0", "horizon_periods"),
        ("window_end = 2021-12-31", "window_end = 2014-12-31", "must not be after"),
        ("propagate = true }\nrates", "propagate = 1 }\nrates", "propagate"),
    ],
)
def test_stress_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_stress(tmp_path, **{old: new}), kinds=KINDS)


def test_the_estimates_need_a_window(tmp_path: Path) -> None:
    text = _stress(tmp_path).read_text(encoding="utf-8")
    start = text.index("[parameters.history]")
    end = text.index("[parameters.reverse]")
    config = tmp_path / "no_history.toml"
    config.write_text(text[:start] + text[end:], encoding="utf-8")
    with pytest.raises(ValidationError, match=r"need \[parameters.history\]"):
        validate_experiment(config, kinds=KINDS)
    short = _stress(
        tmp_path / "short", **{"window_start = 2015-01-01": "window_start = 2020-01-01"}
    )
    result = run_experiment(short, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "24 periods; at least 36" in str(result.record["error"])
