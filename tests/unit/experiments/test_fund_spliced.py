"""Own series continued by their blocks (design note 15.4, step 15.4b).

The spliced series is recomputed here from the files themselves: the fund's NAVs, and a run of
the blocks alone. The history lab with the spliced fund is checked against the blocks' own
60/40 (``example_history_lab.toml``), which it must equal month for month before the fund.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._blocks import parse_own

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
CONFIGS = ROOT / "configs" / "experiments"
FUNDS = CONFIGS / "example_asset_history_funds.toml"
LAB = CONFIGS / "example_history_lab_funds.toml"
BLOCKS_LAB = CONFIGS / "example_history_lab.toml"
_WORLD_AGAINST = "against = { developed_equity = 1.0 }\nter = 0.0020"
_WORLD_SPLICED = 'against = { developed_equity = 1.0 }\nter = 0.0020\nbefore = "blocks"'


def _config(tmp: Path, source: Path, *, out: str, replace: Mapping[str, str] | None = None) -> Path:
    body = source.read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    start = body.index('directory = "')
    end = body.index('"', start + len('directory = "'))
    body = body[:start] + f'directory = "{(tmp / "results" / out).as_posix()}"' + body[end + 1 :]
    path = tmp / f"{out}.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _run(config: Path) -> Path:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return config.parent / "results" / config.stem


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0, keep_default_na=False)


def _nav_returns() -> pd.Series:
    navs = pd.read_csv(BLOCKS / "own_world_fund.csv", index_col=0, parse_dates=True)["WORLD"]
    returns = (navs / navs.shift(1) - 1).iloc[1:]
    returns.index = pd.DatetimeIndex(returns.index) + pd.offsets.MonthEnd(0)
    return returns


# asset_history ----------------------------------------------------------------------------


def test_the_series_is_its_block_before_the_fund_and_the_fund_after(tmp_path: Path) -> None:
    plain = _run(_config(tmp_path, FUNDS, out="plain"))
    spliced = _run(
        _config(tmp_path, FUNDS, out="spliced", replace={_WORLD_AGAINST: _WORLD_SPLICED})
    )
    before = pd.read_csv(plain / "returns.csv", index_col=0, parse_dates=True)
    after = pd.read_csv(spliced / "returns.csv", index_col=0, parse_dates=True)
    fund = _nav_returns()
    # Without the splice the world fund cuts the window to 2016-06; with it, the window is the
    # months the other columns share, from 2015-01, 17 months more.
    assert before.index[0] == pd.Timestamp("2016-06-30")
    assert after.index[0] == pd.Timestamp("2015-01-31")
    assert len(after) == len(before) + 17
    assert after.index[-1] == before.index[-1]
    blocks_months = after.index < pd.Timestamp("2016-06-01")
    assert blocks_months.sum() == 17
    pd.testing.assert_series_equal(
        after.loc[blocks_months, "world"],
        after.loc[blocks_months, "developed_equity"],
        check_names=False,
    )
    own = after.loc[~blocks_months, "world"]
    pd.testing.assert_series_equal(own, fund.loc[own.index], check_names=False, check_freq=False)
    for name in ("world", "developed_equity", "euro_gov_10y", "balanced"):
        pd.testing.assert_series_equal(after.loc[before.index, name], before[name])

    coverage = _csv(spliced, "coverage")
    assert coverage.loc["world", "own_from"] == "2016-06"
    assert (coverage.drop(index="world")["own_from"] == "").all()
    first = coverage["first_month"]
    assert str(first["world"]) == str(first["developed_equity"])
    assert _csv(plain, "coverage").loc["world", "first_month"] == "2016-06"
    assert str(coverage.loc["world", "method"]).endswith(
        "compared with developed_equity 1; continued by its blocks: blocks to 2016-05, "
        "the fund from 2016-06"
    )
    assert "own_from" not in _csv(plain, "coverage").columns
    # The comparison uses the fund's own months only, so the splice changes none of it.
    for table in ("against_blocks", "against_blocks_years", "against_blocks_fit"):
        pd.testing.assert_frame_equal(_csv(spliced, table), _csv(plain, table))
    record = json.loads((spliced / "record.json").read_text(encoding="utf-8"))
    assert (
        "world is the owner's fund from 2016-06 and its blocks (developed_equity 1) before, to "
        "2016-05: the blocks' months carry no fund costs and no measured difference."
    ) in record["notice"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (_WORLD_AGAINST, 'before = "blocks"', "continues the series by the blocks of against"),
        (_WORLD_AGAINST, f'{_WORLD_AGAINST}\nbefore = "fund"', "before"),
    ],
)
def test_before_is_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, FUNDS, out="bad", replace={old: new}), kinds=KINDS)


def test_a_fund_needs_thirty_six_months_of_its_own(tmp_path: Path) -> None:
    lines = (BLOCKS / "own_world_fund.csv").read_text(encoding="utf-8").splitlines()
    for months, ok in ((35, False), (36, True)):
        short = tmp_path / f"world_{months}.csv"
        short.write_text("\n".join(lines[: months + 2]) + "\n", encoding="utf-8")  # header, NAVs
        config = _config(
            tmp_path,
            LAB,
            out=f"short{months}",
            replace={f"{BLOCKS.as_posix()}/own_world_fund.csv": short.as_posix()},
        )
        result = run_experiment(config, kinds=KINDS, overwrite=False)
        assert result.succeeded is ok, result.record.get("error")
        if not ok:
            assert (
                "world has 35 months of its own; a series continued by its blocks needs 36"
                in str(result.record["error"])
            )


# history_lab ------------------------------------------------------------------------------


def test_the_lab_equals_the_blocks_60_40_before_the_fund(tmp_path: Path) -> None:
    funds = _run(_config(tmp_path, LAB, out="lab"))
    blocks = _run(_config(tmp_path, BLOCKS_LAB, out="blocks"))
    path = pd.read_csv(funds / "path.csv", index_col=0, parse_dates=True)
    reference = pd.read_csv(blocks / "path.csv", index_col=0, parse_dates=True)
    assert list(path.index) == list(reference.index)
    before = path.index < pd.Timestamp("2016-06-01")
    columns = ["gross", "net", "gross_real", "net_real", "net_return", "net_real_return"]
    pd.testing.assert_frame_equal(path.loc[before, columns], reference.loc[before, columns])
    pd.testing.assert_series_equal(
        path.loc[before, "weight_world"],
        reference.loc[before, "weight_developed_equity"],
        check_names=False,
    )
    assert not path.loc[~before, "net_return"].equals(reference.loc[~before, "net_return"])

    episodes = _csv(funds, "episodes")
    names = list(episodes.columns)
    assert names[names.index("covered") + 1] == "source"
    assert episodes.loc["covid_2020", "source"] == "fund"
    assert (episodes.loc[episodes["covered"] == "False", "source"] == "").all()
    assert "source" not in _csv(blocks, "episodes").columns
    record = json.loads((funds / "record.json").read_text(encoding="utf-8"))
    assert "world is the owner's fund from 2016-06" in record["notice"]


def test_the_lab_needs_the_inputs_of_the_continuing_blocks(tmp_path: Path) -> None:
    no_market = _config(
        tmp_path, LAB, out="no-market", replace={'kf_developed = "': '# kf_developed = "'}
    )
    with pytest.raises(ValidationError, match="kf_developed"):
        validate_experiment(no_market, kinds=KINDS)
    no_fx = _config(tmp_path, LAB, out="no-fx", replace={'ecb_fx = "': '# ecb_fx = "'})
    result = run_experiment(no_fx, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "ecb_fx" in str(result.record["error"])


def test_the_lab_keeps_one_currency_in_native(tmp_path: Path) -> None:
    config = _config(tmp_path, LAB, out="native", replace={
        'currency = "EUR"\nreal = true': 'currency = "native"\nreal = false',
    })  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "own series world is in EUR and its blocks in ['USD']" in str(result.record["error"])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"against": {"developed_equity": 1.0}}, 'give before = "blocks"'),
        ({"before": "blocks"}, "give against"),
        ({"against": {"developed_equity": 1.0}, "before": "blocks", "ter": 0.002}, "ter"),
        ({"hedged_to": "EUR"}, "hedged_to"),
    ],
)
def test_the_lab_reads_against_only_to_continue(extra: dict[str, object], message: str) -> None:
    spec = {"column": "W", "name_en": "W", "name_it": "W", "asset_class": "equity"}
    parameters = {"own_series": {"world": {**spec, "returns": "total", **extra}}}
    with pytest.raises(ValidationError, match=message):
        parse_own(parameters, spliced=True)  # history_lab's reading


def test_the_lab_reads_a_continued_series() -> None:
    spec = {"column": "W", "name_en": "W", "name_it": "W", "asset_class": "equity"}
    extra = {"against": {"developed_equity": 1.0}, "before": "blocks", "returns": "total"}
    (own,) = parse_own({"own_series": {"world": {**spec, **extra}}}, spliced=True)
    assert own.before
    assert own.against == {"developed_equity": 1.0}
    (plain,) = parse_own({"own_series": {"world": {**spec, "returns": "total"}}}, spliced=True)
    assert not plain.before
