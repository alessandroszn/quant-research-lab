"""Kind ``asset_history``: own series against their blocks (design note 15.4, step 15.4a).

Every value of the example's tables is recomputed here from the files themselves: the funds'
NAVs and a separate run of the blocks alone.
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
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
EXAMPLE = ROOT / "configs" / "experiments" / "example_asset_history_funds.toml"


def _config(
    tmp: Path, *, out: str = "funds", replace: Mapping[str, str] | None = None, text: str = ""
) -> Path:
    body = text or EXAMPLE.read_text(encoding="utf-8")
    body = body.replace('"../../', f'"{ROOT.as_posix()}/')
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    start = body.index('directory = "')
    end = body.index('"', start + len('directory = "'))
    body = body[:start] + f'directory = "{(tmp / "results" / out).as_posix()}"' + body[end + 1 :]
    path = tmp / f"{out}.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _nav_returns(name: str, column: str) -> pd.Series:
    navs = pd.read_csv(BLOCKS / name, index_col=0, parse_dates=True)[column]
    returns = (navs / navs.shift(1) - 1).iloc[1:]
    returns.index = pd.DatetimeIndex(returns.index) + pd.offsets.MonthEnd(0)
    return returns


def _blocks_alone(tmp: Path) -> pd.DataFrame:
    """Run the two blocks alone, over every month they have (from 2015-01)."""
    text = EXAMPLE.read_text(encoding="utf-8")
    text = text[: text.index("[inputs.own_series]")] + text[text.index("[parameters]") :]
    text = text[: text.index("[parameters.own_series.world]")] + text[text.index("[output]") :]
    result = run_experiment(_config(tmp, out="alone", text=text), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp / "results" / "alone" / "returns.csv"
    return pd.read_csv(out, index_col=0, parse_dates=True)


def _annualised(r: np.ndarray) -> float:
    return float(np.prod(1 + r) ** (12 / len(r)) - 1)


def test_the_example_by_hand(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "funds"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert record["outputs"]["against_blocks.csv"]["tag"] == "descriptive"
    assert record["outputs"]["against_blocks_years.csv"]["tag"] == "descriptive"
    assert record["outputs"]["against_blocks_fit.csv"]["tag"] == "in_sample"

    blocks = _blocks_alone(tmp_path)
    world = _nav_returns("own_world_fund.csv", "WORLD")
    balanced = _nav_returns("own_balanced_fund.csv", "BALANCED")
    mixes = {
        "world": blocks["developed_equity"].loc[world.index],
        "balanced": (0.6 * blocks["developed_equity"] + 0.4 * blocks["euro_gov_10y"]).loc[
            balanced.index
        ],
    }
    funds = {"world": world, "balanced": balanced}
    ters = {"world": 0.0020, "balanced": 0.0025}

    table = pd.read_csv(out / "against_blocks.csv", index_col=0)
    assert list(table.index) == ["world", "balanced"]
    assert table.loc["world", "blocks"] == "developed_equity 1"
    assert table.loc["balanced", "blocks"] == "developed_equity 0.6 + euro_gov_10y 0.4"
    # Each fund over its own months, not cut to the run's common window (from 2016-06).
    assert (table.loc["world", "first_month"], table.loc["world", "months"]) == ("2016-06", 67)
    assert (table.loc["balanced", "first_month"], table.loc["balanced", "months"]) == (
        "2015-01",
        84,
    )
    returns = pd.read_csv(out / "returns.csv", index_col=0)
    assert returns.index[0] == "2016-06-30"
    for key, fund in funds.items():
        f, m = fund.to_numpy(), mixes[key].to_numpy()
        row = table.loc[key]
        assert row["last_month"] == "2021-12"
        assert row["fund_annualised"] == pytest.approx(_annualised(f), rel=1e-9)
        assert row["blocks_annualised"] == pytest.approx(_annualised(m), rel=1e-9)
        difference = _annualised(f) - _annualised(m)
        assert row["block_difference"] == pytest.approx(difference, abs=1e-12)
        assert row["block_tracking_error"] == pytest.approx(
            np.std(f - m, ddof=1) * math.sqrt(12), rel=1e-9
        )
        assert row["ter"] == ters[key]
        assert row["difference_plus_ter"] == pytest.approx(difference + ters[key], abs=1e-12)

    fit = pd.read_csv(out / "against_blocks_fit.csv", index_col=0)
    for key, fund in funds.items():
        slope = np.polyfit(mixes[key].to_numpy(), fund.to_numpy(), 1)[0]
        assert fit.loc[key, "beta"] == pytest.approx(slope, rel=1e-9)
        assert fit.loc[key, "correlation"] == pytest.approx(
            np.corrcoef(fund, mixes[key])[0, 1], rel=1e-12
        )

    years = pd.read_csv(out / "against_blocks_years.csv")
    world_years = years[years["series"] == "world"]
    assert list(world_years["year"]) == [2017, 2018, 2019, 2020, 2021]  # 2016 starts in June
    assert list(years[years["series"] == "balanced"]["year"]) == list(range(2015, 2022))
    in_2020 = pd.DatetimeIndex(world.index).year == 2020
    fund_2020 = float(np.prod(1 + world[in_2020])) - 1
    mix_2020 = float(np.prod(1 + mixes["world"][in_2020])) - 1
    row_2020 = world_years[world_years["year"] == 2020].iloc[0]
    assert row_2020["difference"] == pytest.approx(fund_2020 - mix_2020, abs=1e-12)

    coverage = pd.read_csv(out / "coverage.csv", index_col=0)
    assert str(coverage.loc["balanced", "method"]).endswith(
        "; compared with developed_equity 0.6 + euro_gov_10y 0.4"
    )
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "so they are not a tracking difference" in notice


def test_without_against_nothing_is_added(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="plain",
        replace={
            "against = { developed_equity = 1.0 }\nter = 0.0020\n": "",
            "against = { developed_equity = 0.6, euro_gov_10y = 0.4 }\nter = 0.0025\n": "",
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "plain"
    assert not (out / "against_blocks.csv").exists()
    assert "tracking difference" not in (out / "NOTICE.txt").read_text(encoding="utf-8")
    coverage = pd.read_csv(out / "coverage.csv", index_col=0)
    assert "compared with" not in str(coverage.loc["world", "method"])


def test_a_hedged_series_is_described_and_not_compared(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="hedged",
        replace={"against = { developed_equity = 1.0 }\nter = 0.0020\n": 'hedged_to = "EUR"\n'},
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "hedged"
    table = pd.read_csv(out / "against_blocks.csv", index_col=0)
    assert list(table.index) == ["balanced"]
    coverage = pd.read_csv(out / "coverage.csv", index_col=0)
    assert str(coverage.loc["world", "method"]).endswith("; hedged to EUR")


_WORLD = "against = { developed_equity = 1.0 }\nter = 0.0020\n"
_PRICE = 'returns = "total"\n' + _WORLD
_AGAINST = "against = { developed_equity = 1.0 }\n"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (_PRICE, 'returns = "price"\n' + _AGAINST, "returns"),
        (_WORLD, _AGAINST + 'hedged_to = "EUR"\n', "hedged to EUR and the blocks are not"),
        (_WORLD, "against = { developed_equity = 0.9, euro_gov_10y = 0.2 }\n", "add up to 1.1"),
        (_WORLD, "against = { us_equity = 1.0 }\n", r"against names \['us_equity'\], which"),
        (_WORLD, "against = { world_equity = 1.0 }\n", "not a building block"),
        (_WORLD, "ter = 0.0020\n", "ter is shown beside the comparison: give against"),
        (_WORLD, _AGAINST + "ter = 0.07\n", r"ter must be .* 0.07"),
        (_WORLD, _AGAINST + "ter = -0.001\n", r"ter must .* -0.001"),
        (_WORLD, 'hedged_to = "eur"\n', "hedged_to must be a currency code"),
        (_WORLD, "against = 1\n", "must be a table"),
    ],
)
def test_the_comparison_is_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, replace={old: new}), kinds=KINDS)


def test_the_plain_reading_does_not_take_against() -> None:
    from qrlab.experiments.kinds._blocks import parse_own

    spec = {
        "own_series": {
            "gold": {
                "column": "GOLD",
                "name_en": "Gold",
                "name_it": "Oro",
                "asset_class": "gold",
                "returns": "total",
                "against": {"developed_equity": 1.0},
            }
        }
    }
    with pytest.raises(ValidationError, match="against"):
        parse_own(spec)  # neither compared nor spliced: the key is unknown
    assert parse_own(spec, compared=True)[0].against == {"developed_equity": 1.0}


def test_native_currency_needs_one_currency(tmp_path: Path) -> None:
    config = _config(tmp_path, out="native", replace={'currency = "EUR"': 'currency = "native"'})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "own series world is in EUR and its blocks in ['USD']" in str(result.record["error"])
    same = _config(
        tmp_path,
        out="native-eur",
        replace={
            'currency = "EUR"': 'currency = "native"',
            "against = { developed_equity = 1.0 }": "against = { euro_gov_10y = 1.0 }",
        },
    )
    text = same.read_text(encoding="utf-8")
    start = text.index("[parameters.own_series.balanced]")
    same.write_text(text[:start] + text[text.index("[output]") :], encoding="utf-8")
    same.write_text(
        same.read_text(encoding="utf-8").replace('balanced = "', '# balanced = "'),
        encoding="utf-8",
    )
    result = run_experiment(same, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(tmp_path / "results" / "native-eur" / "against_blocks.csv", index_col=0)
    assert table.loc["world", "blocks"] == "euro_gov_10y 1"
