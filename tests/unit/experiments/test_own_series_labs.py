"""Own series in the future, construction and trust labs (design note 22.5, step 22.5a).

The main check is the same answer two ways: an own series whose file holds a block's own
returns, written as month-end prices, must give exactly what the block gives, at the same
place among the columns, on the same seed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from qrlab.blocks import block_returns
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
CONFIGS = ROOT / "configs" / "experiments"
_KF = BLOCKS / "Developed_3_Factors_CSV.zip"

_MAPPING = """file_format = "csv"
skip_rows = 0
value_affixes = []
missing_tokens = []
date_column = "Date"
date_format = "%Y-%m-%d"
delimiter = ","
decimal_separator = "."
thousands_separator = ""
encoding = "utf-8"
currency = "USD"
frequency = "monthly"

[columns."DEV"]
instrument = "DEV"
price_type = "nav"
"""

_OWN = """
[parameters.own_series.dev]
column = "DEV"
name_en = "Developed equities as a file"
name_it = "Azioni sviluppate come file"
asset_class = "equity"
returns = "total"
"""


def _twin(tmp: Path, *, first: str | None = None) -> tuple[Path, Path]:
    """Write ``developed_equity``'s own dollar returns as month-end prices, and their mapping."""
    data = {"Developed_3_Factors": b.load(_KF, "Developed_3_Factors")}
    returns = block_returns(("developed_equity",), data, currency="USD", real=False).returns
    series = returns["developed_equity"]
    if first is not None:
        series = series.loc[first:]
    start = pd.Timestamp(series.index[0]) - pd.offsets.MonthEnd(1)
    prices = pd.concat([pd.Series([100.0], index=[start]), 100.0 * (1.0 + series).cumprod()])
    lines = ["Date,DEV", *(f"{d:%Y-%m-%d},{v!r}" for d, v in prices.items())]
    path = tmp / "dev.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mapping = tmp / "dev_mapping.toml"
    mapping.write_text(_MAPPING, encoding="utf-8")
    return path, mapping


def _config(
    tmp: Path,
    source: str,
    *,
    out: str,
    replace: Mapping[str, str] | None = None,
    own: tuple[Path, Path] | None = None,
    extra: str = "",
) -> Path:
    body = (CONFIGS / source).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    start = body.index('directory = "')
    end = body.index('"', start + len('directory = "'))
    body = body[:start] + f'directory = "{(tmp / "results" / out).as_posix()}"' + body[end + 1 :]
    if own is not None:
        body = body.replace(
            "[parameters]\n",
            f'[inputs.own_series]\ndev = "{own[0].as_posix()}"\n\n'
            f'[inputs.own_series_mapping]\ndev = "{own[1].as_posix()}"\n\n[parameters]\n',
            1,
        )
        body += _OWN + extra
    path = tmp / f"{out}.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _run(config: Path) -> Path:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return config.parent / "results" / config.stem


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0, keep_default_na=False)


def _notice(out: Path) -> str:
    return str(json.loads((out / "record.json").read_text(encoding="utf-8"))["notice"])


def _same(block: pd.DataFrame, own: pd.DataFrame, *, rtol: float = 1e-9) -> None:
    """Check that the two runs' tables agree once the twin's name is the block's."""
    renamed = own.rename(index={"dev": "developed_equity"}, columns={"dev": "developed_equity"})
    for column in renamed.columns:
        if not pd.api.types.is_numeric_dtype(renamed[column]):
            renamed[column] = (
                renamed[column].astype(str).str.replace(r"\bdev\b", "developed_equity", regex=True)
            )
            block[column] = block[column].astype(str)
    pd.testing.assert_frame_equal(renamed, block, check_exact=False, rtol=rtol, atol=rtol * 1e-3)


# future_lab -------------------------------------------------------------------------------

_FUTURE_BLOCKS = ('blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]',)
_FUTURE_FAST = {"paths = 2000": "paths = 300"}


def test_the_future_lab_gives_a_twin_what_it_gives_its_block(tmp_path: Path) -> None:
    order = {_FUTURE_BLOCKS[0]: 'blocks = ["euro_gov_10y", "euro_cash", "developed_equity"]'}
    block = _run(_config(tmp_path, "example_future_lab.toml", out="block",
                         replace=order | _FUTURE_FAST))  # fmt: skip
    twin = {_FUTURE_BLOCKS[0]: 'blocks = ["euro_gov_10y", "euro_cash"]',
            "developed_equity = ": "dev = "}  # fmt: skip
    own = _run(_config(tmp_path, "example_future_lab.toml", out="own",
                       replace=twin | _FUTURE_FAST, own=_twin(tmp_path)))  # fmt: skip
    for table in ("candidates", "fan_real", "drawdowns", "paired", "correlation"):
        _same(_csv(block, table), _csv(own, table))
    assumptions = _csv(own, "assumptions")
    _same(_csv(block, "assumptions").drop(columns="source"), assumptions.drop(columns="source"))
    notice = _notice(own)
    assert "Own series are the owner's files, downloaded by hand" in notice
    assert "An own series is the fund as it was, with its costs" in notice
    assert "Own series are the owner's files" not in _notice(block)


def test_the_window_must_lie_inside_the_funds_months(tmp_path: Path) -> None:
    twin = {_FUTURE_BLOCKS[0]: 'blocks = ["euro_gov_10y", "euro_cash"]',
            "developed_equity = ": "dev = "}  # fmt: skip
    late = _twin(tmp_path, first="2016-06")
    config = _config(tmp_path, "example_future_lab.toml", out="late",
                     replace=twin | _FUTURE_FAST, own=late)  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "start 2015-01 is before the data of ['dev']" in str(result.record["error"])


def test_a_fund_continued_by_its_blocks_reaches_the_window(tmp_path: Path) -> None:
    twin = {_FUTURE_BLOCKS[0]: 'blocks = ["euro_gov_10y", "euro_cash"]',
            "developed_equity = ": "dev = "}  # fmt: skip
    late = _twin(tmp_path, first="2016-06")
    spliced = 'against = { developed_equity = 1.0 }\nbefore = "blocks"\n'
    out = _run(_config(tmp_path, "example_future_lab.toml", out="spliced",
                       replace=twin | _FUTURE_FAST, own=late, extra=spliced))  # fmt: skip
    # Continued by its own block, the twin is the block again, month for month.
    block = _run(_config(tmp_path, "example_future_lab.toml", out="block2",
                         replace={_FUTURE_BLOCKS[0]: 'blocks = ["euro_gov_10y", "euro_cash", '
                                  '"developed_equity"]'} | _FUTURE_FAST))  # fmt: skip
    _same(_csv(block, "candidates"), _csv(out, "candidates"))
    assert "dev is the owner's fund from 2016-06 and its blocks (developed_equity 1) before" in (
        _notice(out)
    )


def test_the_typed_method_takes_no_own_series(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_future_lab_typed.toml", out="typed", own=_twin(tmp_path))
    with pytest.raises(ValidationError, match="the typed method reads no data"):
        validate_experiment(config, kinds=KINDS)


def test_the_future_lab_checks_the_own_series_keys(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_future_lab.toml", out="keys", own=_twin(tmp_path))
    text = config.read_text(encoding="utf-8").replace("[parameters.own_series.dev]",
                                                      "[parameters.own_series.other]")  # fmt: skip
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match="need the same keys"):
        validate_experiment(config, kinds=KINDS)


# construction_lab -------------------------------------------------------------------------

_CONSTRUCTION_BLOCKS = (
    'blocks = ["us_equity", "developed_equity", "euro_gov_10y", "german_gov_10y", "euro_cash"]'
)


def test_the_construction_lab_gives_a_twin_what_it_gives_its_block(tmp_path: Path) -> None:
    order = {_CONSTRUCTION_BLOCKS: 'blocks = ["us_equity", "euro_gov_10y", "german_gov_10y", '
             '"euro_cash", "developed_equity"]', "resamples = 200": "resamples = 100"}  # fmt: skip
    block = _run(_config(tmp_path, "example_construction_lab.toml", out="block", replace=order))
    twin = {_CONSTRUCTION_BLOCKS: 'blocks = ["us_equity", "euro_gov_10y", "german_gov_10y", '
            '"euro_cash"]', "resamples = 200": "resamples = 100",
            "developed_equity = ": "dev = "}  # fmt: skip
    own = _run(_config(tmp_path, "example_construction_lab.toml", out="own", replace=twin,
                       own=_twin(tmp_path)))  # fmt: skip
    # Prices written from returns differ from them by about 1e-16; the optimisers' stopping
    # tolerance turns that into about 1e-8 in some resampled weights, hence 1e-6 here.
    for table in sorted(p.stem for p in block.glob("*.csv")):
        _same(_csv(block, table), _csv(own, table), rtol=1e-6)


def test_the_construction_lab_refuses_native_with_own_series(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_construction_lab.toml", out="native",
                     replace={'currency = "EUR"': 'currency = "native"'},
                     own=_twin(tmp_path))  # fmt: skip
    with pytest.raises(ValidationError, match="own series need the run's currency"):
        validate_experiment(config, kinds=KINDS)


# model_check ------------------------------------------------------------------------------


def test_the_model_check_gives_a_twin_what_it_gives_its_block(tmp_path: Path) -> None:
    fast = {"paths = 1000": "paths = 200"}
    order = {'blocks = ["developed_equity", "euro_gov_10y"]': 'blocks = ["euro_gov_10y", '
             '"developed_equity"]'} | fast  # fmt: skip
    block = _run(_config(tmp_path, "example_model_check.toml", out="block", replace=order))
    twin = {'blocks = ["developed_equity", "euro_gov_10y"]': 'blocks = ["euro_gov_10y"]',
            "developed_equity = ": "dev = "} | fast  # fmt: skip
    own = _run(_config(tmp_path, "example_model_check.toml", out="own", replace=twin,
                       own=_twin(tmp_path)))  # fmt: skip
    for table in sorted(p.stem for p in block.glob("*.csv")):
        _same(_csv(block, table), _csv(own, table))
    assert "Own series are the owner's files" in _notice(own)
    assert "such origins check the blocks, not the fund" not in _notice(own)


def test_the_model_check_says_when_origins_check_the_blocks(tmp_path: Path) -> None:
    twin = {'blocks = ["developed_equity", "euro_gov_10y"]': 'blocks = ["euro_gov_10y"]',
            "developed_equity = ": "dev = ", "paths = 1000": "paths = 200"}  # fmt: skip
    spliced = 'against = { developed_equity = 1.0 }\nbefore = "blocks"\n'
    out = _run(_config(tmp_path, "example_model_check.toml", out="spliced", replace=twin,
                       own=_twin(tmp_path, first="2016-06"), extra=spliced))  # fmt: skip
    assert "such origins check the blocks, not the fund" in _notice(out)


def test_the_model_check_refuses_native_with_own_series(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_model_check.toml", out="native",
                     replace={'currency = "EUR"': 'currency = "native"', "real = true":
                              "real = false"}, own=_twin(tmp_path))  # fmt: skip
    with pytest.raises(ValidationError, match="own series need the run's currency"):
        validate_experiment(config, kinds=KINDS)


# shock_lab --------------------------------------------------------------------------------

_HOLDS = "against = { developed_equity = 0.6, euro_gov_10y = 0.4 }\n"
_OWN_CANDIDATE = {"[parameters.shocks]": "[parameters.candidates.fund]\ndev = 1.0\n\n"
                  "[parameters.shocks]"}  # fmt: skip


def _shocks(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "shocks.csv").set_index(["candidate", "shock"])


def test_a_fund_is_shocked_through_its_blocks(tmp_path: Path) -> None:
    candidates = {"cautious = { developed_equity = 0.3, euro_gov_2y = 0.3, euro_gov_10y = 0.2, "
                  "euro_cash = 0.2 }": "cautious = { developed_equity = 0.3, euro_gov_2y = 0.3, "
                  "euro_gov_10y = 0.2, euro_cash = 0.2 }\nfund = { dev = 1.0 }"}  # fmt: skip
    out = _run(_config(tmp_path, "example_shock_lab.toml", out="through", replace=candidates,
                       own=_twin(tmp_path), extra=_HOLDS))  # fmt: skip
    shocks = _shocks(out)
    # By hand: 0.6 * ((1 - 0.30)(1 - 0.10) - 1) + 0.4 * (exp(-0.02 * 10) - 1)
    # = 0.6 * -0.37 + 0.4 * -0.1812692469 = -0.2945076988; the fund is the balanced mix.
    fund = shocks.loc[("fund", "all_together"), "nominal_return"]
    assert fund == pytest.approx(-0.2945076988, abs=1e-10)
    for shock in ("equities_down", "rates_up", "dollar_down", "inflation_high", "all_together"):
        assert shocks.loc[("fund", shock), "nominal_return"] == pytest.approx(
            shocks.loc[("balanced", shock), "nominal_return"], abs=1e-15
        )
    coverage = pd.read_csv(out / "coverage.csv").set_index(["shock", "block"])
    assert coverage.loc[("all_together", "dev"), "rules"] == (
        "through its blocks: equity, rates, currency"
    )
    assert "Own series are shocked through the blocks of their against" in _notice(out)


def test_a_fund_without_against_takes_only_a_typed_move(tmp_path: Path) -> None:
    typed = {"equities_down = { equity = -0.30 }": "equities_down = { equity = -0.30 }\n"
             "fund_typed = { blocks = { dev = -0.25 } }"} | _OWN_CANDIDATE  # fmt: skip
    out = _run(_config(tmp_path, "example_shock_lab.toml", out="bare", replace=typed,
                       own=_twin(tmp_path)))  # fmt: skip
    shocks = _shocks(out)
    assert shocks.loc[("fund", "equities_down"), "nominal_return"] == 0.0
    assert shocks.loc[("fund", "fund_typed"), "nominal_return"] == -0.25
    coverage = pd.read_csv(out / "coverage.csv", keep_default_na=False).set_index(
        ["shock", "block"]
    )
    assert coverage.loc[("equities_down", "dev"), "note"] == (
        "not shocked: without against, only a typed or a propagated move reaches an own series"
    )


def test_a_fund_in_the_window_is_propagated_from_its_own_months(tmp_path: Path) -> None:
    # The twin is developed_equity itself, so its beta on it is 1 and its move the shock's.
    no_reverse = {"[parameters.reverse]\nlosses = [0.10, 0.25]\nhorizon_periods = 12\n": ""}
    out = _run(_config(tmp_path, "example_shock_lab_stress.toml", out="spread",
                       replace=_OWN_CANDIDATE | no_reverse, own=_twin(tmp_path)))  # fmt: skip
    spread = pd.read_csv(out / "propagated.csv").set_index(["shock", "block"])
    assert spread.loc[("equities_down_spread", "dev"), "move"] == pytest.approx(-0.30, abs=1e-9)
    assert spread.loc[("equities_down_spread", "dev"), "r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert _shocks(out).loc[("fund", "equities_down_spread"), "nominal_return"] == (
        pytest.approx(-0.30, abs=1e-9)
    )
    assert "Own series are the owner's files" in _notice(out)


def test_the_reverse_stress_reads_a_fund_from_the_window(tmp_path: Path) -> None:
    blocks = {'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]':
              'blocks = ["euro_gov_10y", "euro_cash"]',
              "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }":
              "balanced = { dev = 0.6, euro_gov_10y = 0.4 }",
              "cautious = { developed_equity = 0.3, euro_gov_10y = 0.4, euro_cash = 0.3 }":
              "cautious = { dev = 0.3, euro_gov_10y = 0.4, euro_cash = 0.3 }"}  # fmt: skip
    out = _run(_config(tmp_path, "example_shock_lab_stress.toml", out="reverse", replace=blocks,
                       own=_twin(tmp_path)))  # fmt: skip
    moves = pd.read_csv(out / "reverse_moves.csv")
    assert set(moves["block"]) == {"euro_gov_10y", "euro_cash", "dev"}
    # The same run on the block itself gives the same distances: the twin is the block.
    block = _run(
        _config(
            tmp_path,
            "example_shock_lab_stress.toml",
            out="reverse_block",
            replace={
                'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]': (
                    'blocks = ["euro_gov_10y", "euro_cash", "developed_equity"]'
                )
            },
        )
    )
    distance = pd.read_csv(out / "reverse.csv")["distance"]
    pd.testing.assert_series_equal(distance, pd.read_csv(block / "reverse.csv")["distance"],
                                   rtol=1e-6)  # fmt: skip


def test_a_fund_equal_to_a_block_is_refused_by_the_reverse_stress(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_shock_lab_stress.toml", out="collinear",
                     replace=_OWN_CANDIDATE, own=_twin(tmp_path))  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "['dev', 'developed_equity'] move together exactly" in str(result.record["error"])


def test_the_shock_lab_refuses_a_hedged_fund(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_shock_lab.toml", out="hedged", replace=_OWN_CANDIDATE,
                     own=_twin(tmp_path), extra='hedged_to = "EUR"\n')  # fmt: skip
    with pytest.raises(ValidationError, match="hedged_to: the blocks are not hedged"):
        validate_experiment(config, kinds=KINDS)


def test_a_price_series_may_say_what_it_holds_in_the_shock_lab(tmp_path: Path) -> None:
    config = _config(tmp_path, "example_shock_lab.toml", out="price", replace=_OWN_CANDIDATE,
                     own=_twin(tmp_path), extra=_HOLDS)  # fmt: skip
    text = config.read_text(encoding="utf-8").replace('returns = "total"', 'returns = "price"')
    config.write_text(text, encoding="utf-8")
    validate_experiment(config, kinds=KINDS)
