"""The risk report read straight from the owner's price files (design note 22.5, step 22.5b).

The main check is the same answer two ways: the report on the price files must equal the report
on a returns file holding what :func:`qrlab.blocks.aligned_returns` builds from them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from qrlab.blocks import PriceFile, aligned_returns
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
OWN = ROOT / "examples" / "data" / "own_prices"
EXAMPLE = "example_risk_report_prices.toml"
_FX = ROOT / "examples" / "data" / "blocks" / "eurofxref-hist.zip"
WORLD = "world_fund_nav_usd.csv"
_TABLES = ("covariance", "contributions", "var_es", "var_backtest", "traffic_light")


def _config(tmp: Path, *, out: str, replace: Mapping[str, str] | None = None) -> Path:
    body = (
        (CONFIGS / EXAMPLE).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    )
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    body = body.replace(
        'directory = "' + f"{ROOT.as_posix()}/results/example-risk-report-prices" + '"',
        f'directory = "{(tmp / "results" / out).as_posix()}"',
    )
    path = tmp / f"{out}.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _run(config: Path) -> Path:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return config.parent / "results" / config.stem


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


def _files() -> dict[str, PriceFile]:
    world = pd.read_csv(OWN / "world_fund_nav_usd.csv", index_col=0, parse_dates=True)["NAV"]
    europe = pd.read_csv(OWN / "europe_fund_price_eur.csv", index_col=0, parse_dates=True)
    return {
        "world": PriceFile(world, "USD", "nav"),
        "europe": PriceFile(europe["Close"], "EUR", "price"),
    }


def _fx() -> pd.DataFrame:
    return b.load(_FX, "eurofxref-hist").data


def test_the_example_equals_the_report_on_its_returns(tmp_path: Path) -> None:
    prices = _run(_config(tmp_path, out="prices"))
    aligned = aligned_returns(_files(), frequency="weekly", repeated="drop", currency="EUR",
                              fx=_fx())  # fmt: skip
    returns = tmp_path / "returns.csv"
    aligned.returns.to_csv(returns, date_format="%Y-%m-%d", float_format="%.17g")
    body = (CONFIGS / "example_risk_report.toml").read_text(encoding="utf-8")
    body = body.replace('"../../examples/data/asset_returns.csv"', f'"{returns.as_posix()}"')
    for old, new in {
        "confidence = 0.95": "confidence = 0.99",
        "periods_per_year = 12": "periods_per_year = 52",
        'returns_price_type = "total_return"': 'returns_price_type = "price"',
        "weights = { equity_world = 0.4, equity_em = 0.2, bonds = 0.3, cash = 0.1 }":
            "weights = { world = 0.6, europe = 0.4 }",
        'covariance = { estimator = "ledoit_wolf" }': 'covariance = { estimator = "sample" }',
        "warmup = 24": "warmup = 26",
        'window = 60, model = "historical"': 'window = 104, model = "historical"',
        '"../../results/example-risk-report"': f'"{(tmp_path / "results" / "file").as_posix()}"',
    }.items():  # fmt: skip
        assert old in body, old
        body = body.replace(old, new)
    (tmp_path / "file.toml").write_text(body, encoding="utf-8")
    from_file = _run(tmp_path / "file.toml")
    for name in _TABLES:
        pd.testing.assert_frame_equal(_csv(prices, name), _csv(from_file, name), rtol=1e-12)
    coverage = _csv(prices, "coverage")
    assert list(coverage.index) == ["world", "europe"]
    assert coverage.loc["world", "repeated_prices"] == 6
    assert coverage.loc["world", "converted"]
    assert not coverage.loc["europe", "converted"]
    assert coverage.loc["europe", "price_type"] == "price"
    record = json.loads((prices / "record.json").read_text(encoding="utf-8"))
    assert record["scalars"]["common_days"]["value"] == aligned.common_days


def test_the_notice_says_what_was_built_and_left_out(tmp_path: Path) -> None:
    out = _run(_config(tmp_path, out="notice"))
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    for words in (
        "weekly, in EUR",
        "nothing is filled",
        "ECB reference rate of the same day",
        "6 days repeating the previous price were dropped",
        "europe: price returns leave the dividends out",
        "The last week is still running",
        "Returns declared as price returns",
        "not investment advice",
    ):
        assert words in notice, words


def test_all_total_return_series_are_declared_total_return(tmp_path: Path) -> None:
    replace = {
        'returns = "price"': 'returns = "total"',
        'repeated_prices = "drop"': 'repeated_prices = "keep"',
        'frequency = "weekly"': 'frequency = "daily"',
        "periods_per_year = 52": "periods_per_year = 252",
        "window = 104": "window = 500",
    }
    (tmp_path / "europe_mapping.toml").write_text(
        (OWN / "europe_fund_price_eur_mapping.toml")
        .read_text(encoding="utf-8")
        .replace('price_type = "price"', 'price_type = "total_return"'),
        encoding="utf-8",
    )
    replace[f'"{ROOT.as_posix()}/examples/data/own_prices/europe_fund_price_eur_mapping.toml"'] = (
        f'"{(tmp_path / "europe_mapping.toml").as_posix()}"'
    )
    config = _config(tmp_path, out="total")
    body = config.read_text(encoding="utf-8")
    for old, new in replace.items():
        assert old in body, old
        body = body.replace(old, new)
    config.write_text(body, encoding="utf-8")
    out = _run(config)
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Returns declared as price returns" not in notice
    assert "6 days repeat the previous price and are kept as zero returns" in notice
    assert "understate daily correlations" in notice


def test_native_with_two_currencies_is_refused(tmp_path: Path) -> None:
    config = _config(tmp_path, out="native", replace={'currency = "EUR"': 'currency = "native"'})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "files in USD and EUR" in result.record["error"]


def test_a_conversion_without_the_ecb_rates_is_refused(tmp_path: Path) -> None:
    config = _config(tmp_path, out="no_fx")
    body = config.read_text(encoding="utf-8")
    start = body.index("ecb_fx = ")
    body = body[:start] + body[body.index("\n", start) + 1 :]
    config.write_text(body, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "need ['ecb_fx'] to be shown in EUR" in result.record["error"]


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        (
            {"[parameters]\n": '[parameters]\nreturns_price_type = "price"\n'},
            r"leave \['returns_price_type'\] out",
        ),
        ({"[parameters.prices]": "[parameters.unused]"}, "unused"),
        ({'frequency = "weekly"': 'frequency = "hourly"'}, "frequency"),
        ({'currency = "EUR"': 'currency = "euro"'}, "an ISO code or 'native'"),
        ({'repeated_prices = "drop"': 'repeated_prices = "fill"'}, "repeated_prices"),
        (
            {"[inputs]\n": f'[inputs]\nreturns = "{(OWN / WORLD).as_posix()}"\n'},
            "either a returns file or own series, not both",
        ),
    ],
)
def test_refusals(tmp_path: Path, replace: Mapping[str, str], message: str) -> None:
    config = _config(tmp_path, out="refused", replace=replace)
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_a_returns_file_still_needs_its_format_and_no_prices(tmp_path: Path) -> None:
    body = (CONFIGS / "example_risk_report.toml").read_text(encoding="utf-8")
    body = body.replace('"../../', f'"{ROOT.as_posix()}/')
    start = body.index("returns_format = ")
    without = body[:start] + body[body.index("\n", start) + 1 :]
    (tmp_path / "a.toml").write_text(without, encoding="utf-8")
    with pytest.raises(ValidationError, match=r"needs \['returns_format'\] for a returns file"):
        validate_experiment(tmp_path / "a.toml", kinds=KINDS)
    prices = body.replace(
        "backtest = {", 'prices = { frequency = "daily", currency = "EUR", repeated_prices = '
        '"keep" }\nbacktest = {'
    )  # fmt: skip
    (tmp_path / "b.toml").write_text(prices, encoding="utf-8")
    with pytest.raises(ValidationError, match="prices goes with own_series"):
        validate_experiment(tmp_path / "b.toml", kinds=KINDS)
    fx = body.replace("[inputs]\n", f'[inputs]\necb_fx = "{_FX.as_posix()}"\n')
    (tmp_path / "c.toml").write_text(fx, encoding="utf-8")
    with pytest.raises(ValidationError, match="a returns file needs no own series or ECB rates"):
        validate_experiment(tmp_path / "c.toml", kinds=KINDS)


def test_the_example_files_are_the_generated_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import make_example_own_prices as own

    monkeypatch.setattr(own, "ROOT", tmp_path)
    monkeypatch.setattr(own, "OUTPUT", tmp_path / "own_prices")
    assert own.main() == 0
    for name in (own.WORLD, own.EUROPE):
        assert (tmp_path / "own_prices" / name).read_bytes() == (OWN / name).read_bytes(), (
            f"{name}: run uv run python scripts/make_example_own_prices.py"
        )
    assert "wrote own_prices" in capsys.readouterr().out.replace("\\", "/")
