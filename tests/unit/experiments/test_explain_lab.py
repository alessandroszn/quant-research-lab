"""Kind ``explain_lab`` end to end on its examples, and its refusals (design note 22.19)."""

from __future__ import annotations

import json
import tomllib
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _factor_files as ff

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
FACTORS, ATTRIBUTION, LUCK = (
    f"example_explain_lab{end}.toml" for end in ("", "_attribution", "_luck")
)
DIFFERENCE = "\n[parameters.difference]\nblock_length = 6\nhac_lags = 6\nresamples = 199\n"
SHARES = 'shares = ["market", "size", "value", "profitability", "investment", "momentum"]'


def _localise(tmp: Path, name: str, replace: Mapping[str, str] | None = None) -> Path:
    """Copy an example into ``tmp`` with absolute inputs, a temporary output and changes."""
    text = (CONFIGS / name).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    given = tomllib.loads(text)["output"]["directory"]
    text = text.replace(f'"{given}"', f'"{(tmp / "out").as_posix()}"')
    for old, new in (replace or {}).items():
        assert old in text, old
        text = text.replace(old, new)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def _run(tmp: Path, name: str, replace: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run an example; return its record's tables, read back, and its notice."""
    result = run_experiment(_localise(tmp, name, replace), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert {o["tag"] for n, o in record["outputs"].items() if n.endswith(".csv")} == {"in_sample"}
    tables = {p.stem: pd.read_csv(p, index_col=0, keep_default_na=False) for p in out.glob("*.csv")}
    return {**tables, "notice": (out / "NOTICE.txt").read_text(encoding="utf-8"),
            "months": record["scalars"]["months"]["value"]}  # fmt: skip


def _warnings(run: dict[str, Any]) -> list[tuple[str, str]]:
    if "warnings" not in run:
        return []
    return [(str(n), str(w)) for n, w in run["warnings"].itertuples(index=False)]


# --------------------------------------------------------------------- the three questions
def test_what_it_depends_on(tmp_path: Path) -> None:
    run = _run(tmp_path, FACTORS)
    assert run["months"] == 84.0
    found = run["exposures"].set_index("factor")
    # The example asks for no block: it holds bonds, so ten-year ones are added.
    assert list(found.index) == [*ff.SHARES, "euro_gov_10y"]
    # 50 % is the market's own block and 20 % the bond's; the US file is made up on its own.
    assert found.loc["market", "sensitivity"] == pytest.approx(0.5, abs=0.15)
    assert found.loc["euro_gov_10y", "sensitivity"] == pytest.approx(0.2, abs=0.1)
    rest = run["unexplained"].iloc[0]
    assert rest["explained"] + rest["unexplained"] == pytest.approx(rest["excess_return"])
    assert found["contribution"].sum() == pytest.approx(rest["explained"])
    moving = run["rolling"]
    assert len(moving) == 84 - 36 + 1
    assert (moving["market_lower"] < moving["market"]).all()
    assert (moving["market"] < moving["market_upper"]).all()
    assert _warnings(run) == [
        ("", "the moving windows have 36 months for 8 coefficients: fewer than ten for each")
    ]
    assert "attribution" not in run
    assert "difference" not in run


def test_why_it_did_better(tmp_path: Path) -> None:
    run = _run(tmp_path, ATTRIBUTION)
    parts = run["attribution"].set_index(["part", "segment"])["effect"]
    total = parts.pop(("total", ""))
    assert parts.sum() == pytest.approx(total, abs=1e-12)
    growth = run["growth"].iloc[-1]
    assert total == pytest.approx(growth["mostly_shares"] - growth["reference"])
    assert set(parts.index) == {
        ("weights", "equity"), ("weights", "government_bond"), ("choices", "equity"),
        ("currency", "USD"), ("costs", ""),
    }  # fmt: skip
    costs = run["summary"].set_index("portfolio")["yearly_cost"]
    assert costs.to_dict() == {"mostly_shares": 0.002, "reference": 0.0015}


def test_is_it_luck(tmp_path: Path) -> None:
    run = _run(tmp_path, LUCK, {"resamples = 4999": "resamples = 499"})
    table = run["difference"].set_index("portfolio")
    assert list(table.index) == ["mostly_shares", "calm"]
    assert (table["adjusted_pvalue"] >= table["pvalue"]).all()
    # An interval holds zero exactly when the test does not reject
    inside = (table["lower"] < 0.0) & (table["upper"] > 0.0)
    assert (inside == (table["pvalue"] > 0.05)).all()
    summary = run["summary"].set_index("portfolio")["sharpe"]
    # The test divides by the deviation over n, the summary by the one over n - 1
    expected = summary.drop("reference") * (84 / 83) ** 0.5
    assert table["sharpe"].to_dict() == pytest.approx(expected.to_dict())
    lengths = run["other_block_lengths"]
    assert lengths[lengths["portfolio"] == "calm"]["block_length"].tolist() == [1, 3, 6, 12]
    assert "cannot tell them apart" in run["notice"]
    assert "allow for 2 portfolios (Holm)" in run["notice"]


def test_the_three_together_on_the_same_months(tmp_path: Path) -> None:
    run = _run(tmp_path, FACTORS, {
        'hypothesis = "descriptive"': 'hypothesis = "descriptive"\nseed = 7',
        "[output]": f"[parameters.attribution]\n{DIFFERENCE}\n[output]",
        SHARES: 'shares = ["market"]', "window = 36\n": "",
    })  # fmt: skip
    assert {"exposures", "unexplained", "attribution", "difference"} <= set(run)
    assert "rolling" not in run
    assert _warnings(run) == []


# ------------------------------------------------------------------------- the investor's money
def test_the_market_s_own_block_has_sensitivity_one(tmp_path: Path) -> None:
    # Only with the factors turned into euros: as published, in dollars, it would not be 1.
    old = "developed_equity = 0.5\nus_equity = 0.3\neuro_gov_10y = 0.2\n"
    run = _run(tmp_path, FACTORS, {
        old: "developed_equity = 1.0\n", SHARES: 'shares = ["market", "size"]',
        "window = 36\n": "",
    })  # fmt: skip
    found = run["exposures"].set_index("factor")["sensitivity"]
    assert found["market"] == pytest.approx(1.0, abs=1e-9)
    assert found["size"] == pytest.approx(0.0, abs=1e-9)
    assert run["unexplained"].iloc[0]["unexplained"] == pytest.approx(0.0, abs=1e-9)
    assert _warnings(run) == [
        ("mostly_shares", "it holds only blocks used as factors: its sensitivities are its "
                          "weights by construction")
    ]  # fmt: skip


# --------------------------------------------------------------------------- warnings
def test_bonds_without_a_bond_factor(tmp_path: Path) -> None:
    run = _run(tmp_path, FACTORS, {SHARES: SHARES + "\nblocks = []", "window = 36": "window = 90"})
    assert _warnings(run) == [
        ("mostly_shares", "it holds bonds and no factor stands for them: their return ends up in "
                          "the unexplained part"),
        ("", "no moving windows: they need more than 90 months, there are 84"),
    ]  # fmt: skip
    assert "No moving windows: they need" in run["notice"]


def _rewritten(tmp: Path, change: Callable[[list[str]], list[str]]) -> dict[str, str]:
    """Write the five-factor file with its lines changed; return the config's replacement."""
    source = ROOT / "examples" / "data" / "blocks" / "Developed_5_Factors_CSV.zip"
    with zipfile.ZipFile(source) as archive:
        name = archive.namelist()[0]
        lines = archive.read(name).decode().split("\r\n")
    written = tmp / source.name
    with zipfile.ZipFile(written, "w") as archive:
        archive.writestr(name, "\r\n".join(change(lines)))
    return {source.as_posix(): written.as_posix()}


def test_factors_that_move_together_and_few_months(tmp_path: Path) -> None:
    def half_the_market(lines: list[str]) -> list[str]:
        rows = [x.split(",") for x in lines]
        return [
            ",".join([r[0], r[1], f"{float(r[1]) / 2:8.2f}", *r[3:]]) if r[0].isdigit() else x
            for x, r in zip(lines, rows, strict=True)
        ]

    run = _run(tmp_path / "run", FACTORS, {
        **_rewritten(tmp_path, half_the_market), "window = 36\n": "",
        "confidence = 0.95": "confidence = 0.95\nstart = 2016-01-01\nend = 2020-12-31",
    })  # fmt: skip
    assert [w for _, w in _warnings(run)] == [
        "60 months for 8 coefficients: fewer than ten for each",
        "market and size move almost together (correlation 0.91): their two sensitivities are "
        "hard to tell apart",
    ]


def test_the_same_factor_twice_is_refused(tmp_path: Path) -> None:
    path = _localise(tmp_path, FACTORS, {SHARES: SHARES + '\nblocks = ["developed_equity"]'})
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert "market and developed_equity are the same factor" in str(result.record["error"])


def test_a_factor_file_that_ends_before(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", FACTORS, {
        **_rewritten(tmp_path, lambda lines: [x for x in lines if not x.startswith("2021")]),
        SHARES: 'shares = ["market"]', "window = 36\n": "",
    })  # fmt: skip
    assert run["months"] == 72.0
    assert _warnings(run) == [
        ("", "the factor files run from 2015-01 to 2020-12: the portfolios' other months are "
             "left out")
    ]  # fmt: skip


# --------------------------------------------------------------------------- refusals
REFUSED = (
    (FACTORS, {"[parameters.factors]": "[parameters.other]"}, "other"),
    (ATTRIBUTION, {"[parameters.attribution]\n": ""}, "at least one question"),
    (FACTORS, {'currency = "EUR"': 'currency = "native"'}, "in one currency"),
    (FACTORS, {'risk_free = "euro_cash"\n': ""}, "set risk_free"),
    (FACTORS, {'"euro_cash"': '"us_cash"'}, "must be cash in EUR"),
    (FACTORS, {'"euro_cash"': '"euro_gov_10y"'}, "must be cash in EUR"),
    (FACTORS, {'region = "developed"\n': ""}, "region is needed"),
    (FACTORS, {SHARES: "shares = []"}, "goes with share factors"),
    (FACTORS, {SHARES: "shares = []\nblocks = []", 'region = "developed"\n': ""}, "at least one"),
    (FACTORS, {SHARES: SHARES + '\nblocks = ["euro_cash"]'}, "not a risk"),
    (FACTORS, {'"euro_cash"': '"jst_bills_ita"'}, "must be cash in EUR"),
    (FACTORS, {SHARES: SHARES + '\nblocks = ["jst_equity_ita"]'}, "is annual"),
    (ATTRIBUTION, {'blocks = ["developed': 'blocks = ["jst_equity_ita", "developed'}, "annual"),
    (FACTORS, {'"size", ': '"size", "size", '}, "listed twice"),
    (FACTORS, {'"size", ': '"beauty", '}, "unknown"),
    (FACTORS, {"window = 36": "window = 24"}, "window"),
    (FACTORS, {'kf_us = ': 'kf_japan = '}, "kf_us"),
    (FACTORS, {"momentum_developed = ": "momentum_us = "}, "momentum_developed"),
    (FACTORS, {"us_equity = 0.3": "us_equity = -0.3"}, "mostly_shares"),
    (FACTORS, {"candidates.mostly_shares": "candidates.reference"}, "cannot be called"),
    (FACTORS, {'type = "calendar"\nevery = 12': 'type = "trade_on_signal"'}, "no signal"),
    (FACTORS, {"confidence = 0.95": "confidence = 1.5"}, "confidence"),
    (FACTORS, {"confidence = 0.95": "confidence = 0.95\nstart = 2020-01-01\nend = 2019-01-01"},
     "after end"),
    (ATTRIBUTION, {"reference = 0.0015": "other = 0.0015"}, "not portfolios"),
    (ATTRIBUTION, {"mostly_shares = 0.002": "mostly_shares = 1.0"}, "less than 1"),
    (ATTRIBUTION, {"[parameters.attribution]\n": '[parameters.attribution.classes]\ngold = "x"\n'},
     "not chosen"),
    (LUCK, {"developed_equity = 0.3\neuro_gov_10y = 0.7": "developed_equity = 0.6\n"
            "euro_gov_10y = 0.4"}, "calm is the reference itself"),
    (LUCK, {"resamples = 4999": "resamples = 199", "confidence = 0.95": "confidence = 0.999"},
     "too few"),
    (LUCK, {"seed = 20261226\n": ""}, "seed"),
    (ATTRIBUTION, {'hypothesis = "descriptive"': 'hypothesis = "descriptive"\nseed = 1'}, "seed"),
)  # fmt: skip


@pytest.mark.parametrize(("name", "replace", "said"), REFUSED)
def test_refused(tmp_path: Path, name: str, replace: dict[str, str], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        validate_experiment(_localise(tmp_path, name, replace), kinds=KINDS)


def test_at_most_four_portfolios(tmp_path: Path) -> None:
    more = "".join(
        f"[parameters.candidates.p{k}]\ndeveloped_equity = 0.{k}\neuro_gov_10y = 0.{10 - k}\n"
        for k in range(1, 5)
    )
    path = _localise(tmp_path, ATTRIBUTION, {"[parameters.reference]": more
                                             + "\n[parameters.reference]"})  # fmt: skip
    with pytest.raises(ValidationError, match="at most 4"):
        validate_experiment(path, kinds=KINDS)


def test_fewer_than_36_months_names_each_series(tmp_path: Path) -> None:
    path = _localise(tmp_path, ATTRIBUTION, {
        "confidence = 0.95": "confidence = 0.95\nstart = 2019-06-01"})  # fmt: skip
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    said = str(result.record["error"])
    assert "only 31 months in common, at least 36" in said
    assert "us_equity 2015-01 to 2021-12" in said


# --------------------------------------------------------------------------- what it reads
def test_what_a_config_needs() -> None:
    typed: dict[str, object] = {
        "blocks": ["euro_gov_10y"],
        "currency": "EUR",
        "candidates": {"a": {"mine": 0.5, "euro_gov_10y": 0.5}},
        "own_series": {"mine": {"asset_class": "gold"}},
        "factors": {"region": "us", "shares": ["market"]},
    }
    needs = ff.needs(typed)
    # Euro blocks only, and still the exchange rates: the factors are published in dollars.
    assert needs.factor_blocks == ("euro_gov_10y", "gold_implied")
    assert needs.files == ("F-F_Research_Data_5_Factors_2x3",)
    assert "eurofxref-hist" in needs.datasets
    alone = ff.needs({**typed, "factors": {"region": "us", "shares": ["market"], "blocks": []}})
    assert alone.datasets == ("eurofxref-hist", "yc_aaa_spot_10y", "yc_aaa_spot_9y")
    dollars = ff.needs({**typed, "blocks": [], "currency": "USD", "candidates": {}})
    assert dollars.datasets == ()
    assert ff.default_blocks({"credit"}, "GBP") == ("uk_gov_10y",)
    assert ff.default_blocks({"equity", "cash"}, "EUR") == ()
    assert ff.needs({"factors": "x", "blocks": "y"}).files == ()  # typed wrong: the kind says so
