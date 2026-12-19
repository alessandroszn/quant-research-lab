"""Kind ``asset_history`` end to end on the synthetic example files (design note 14.1)."""

from __future__ import annotations

import io
import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import CATALOGUE
from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.asset_history import INPUTS

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
FILES = {
    "kf_us": "F-F_Research_Data_Factors_CSV.zip",
    "kf_developed": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
    "yc_9y": "yc_aaa_spot_9y.csv",
    "yc_10y": "yc_aaa_spot_10y.csv",
}
PARAMETERS = """[parameters]
blocks = ["us_equity", "developed_equity", "euro_gov_10y", "euro_cash"]
currency = "EUR"
real = true
start = 2016-01-01
"""


def _config(
    tmp: Path,
    *,
    out: str = "run",
    inputs: Mapping[str, str] | None = None,
    replace: Mapping[str, str] | None = None,
) -> Path:
    chosen = FILES if inputs is None else inputs
    lines = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in chosen.items())
    body = PARAMETERS
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    text = (
        '[experiment]\nname = "assets"\nkind = "asset_history"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"assets-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_kind_declaration() -> None:
    kind = KINDS["asset_history"]
    assert kind.inputs == ()
    assert kind.optional_inputs == tuple(INPUTS)
    assert not kind.needs_seed
    assert kind.schema is not None
    choices = kind.schema.parameters[0].item
    assert choices is not None
    assert set(choices.choices) == set(CATALOGUE)


def test_the_example_runs_through_the_cli(tmp_path: Path) -> None:
    assert main(["run", str(_config(tmp_path))]) == 0
    out = tmp_path / "results" / "run"
    record = _record(out)
    assert record["status"] == "success", record["error"]
    for name in ("returns.csv", "growth.csv", "coverage.csv", "summary.csv"):
        assert record["outputs"][name]["tag"] == "descriptive"  # type: ignore[index]
    scalars = record["scalars"]
    assert scalars["months"]["value"] == 72.0  # type: ignore[index]
    assert scalars["first_month"]["value"] == "2016-01"  # type: ignore[index]
    assert scalars["last_month"]["value"] == "2021-12"  # type: ignore[index]
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "index proxies or models, not funds" in notice
    assert "constant-maturity zero-coupon bond" in notice
    assert "not investment advice" in notice

    returns = pd.read_csv(out / "returns.csv", index_col=0, parse_dates=True)
    assert list(returns.columns) == ["us_equity", "developed_equity", "euro_gov_10y", "euro_cash"]
    growth = pd.read_csv(out / "growth.csv", index_col=0, parse_dates=True)
    assert growth.iloc[-1].to_numpy() == pytest.approx((1 + returns).prod().to_numpy())
    coverage = pd.read_csv(out / "coverage.csv", index_col=0)
    assert coverage.loc["euro_gov_10y", "construction"] == "model"
    assert coverage.loc["us_equity", "first_month"] == "2015-01"  # the files start in December
    assert coverage.loc["euro_cash", "sources"] == "eonia, estr"

    # The summary, by hand from the returns it describes.
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    for name in returns.columns:
        r = returns[name].to_numpy()
        n = len(r)
        assert summary.loc[name, "months"] == n
        assert summary.loc[name, "annualised_return"] == pytest.approx(
            np.prod(1 + r) ** (12 / n) - 1, rel=1e-12
        )
        assert summary.loc[name, "annualised_volatility"] == pytest.approx(
            np.std(r, ddof=1) * math.sqrt(12), rel=1e-12
        )
        wealth = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
        assert summary.loc[name, "max_drawdown"] == pytest.approx(
            float(np.min(wealth / peak - 1)), rel=1e-12
        )
        worst = min(np.prod(1 + r[i : i + 12]) - 1 for i in range(n - 11))
        assert summary.loc[name, "worst_12_months"] == pytest.approx(worst, rel=1e-12)


def test_us_equities_in_dollars_are_the_published_market(tmp_path: Path) -> None:
    """Native and nominal: Mkt-RF + RF, read straight from the zip, in percent."""
    config = _config(
        tmp_path,
        out="usd",
        inputs={"kf_us": FILES["kf_us"]},
        replace={
            '"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"': '"us_equity"',
            'currency = "EUR"': 'currency = "native"',
            "real = true": "real = false",
            "start = 2016-01-01": "end = 2015-06-30",
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "usd"
    with zipfile.ZipFile(BLOCKS / FILES["kf_us"]) as archive:
        text = archive.read("F-F_Research_Data_Factors.csv").decode()
    rows = [line.split(",") for line in text.splitlines()[3:10]]  # December 2014 to June 2015
    assert rows[0][0] == "201412"
    expected = [(float(row[1]) + float(row[4])) / 100 for row in rows]
    returns = pd.read_csv(out / "returns.csv", index_col=0)
    assert returns.index.tolist() == ["2014-12-31", "2015-01-31", "2015-02-28", "2015-03-31",
                                      "2015-04-30", "2015-05-31", "2015-06-30"]  # fmt: skip
    assert returns["us_equity"].tolist() == pytest.approx(expected, rel=1e-12)
    assert "zero-coupon" not in (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert _record(out)["scalars"]["months"]["value"] == 7.0  # type: ignore[index]
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    assert np.isnan(summary["worst_12_months"].to_numpy()).all()  # fewer than 12 months


def test_the_inputs_the_blocks_need(tmp_path: Path) -> None:
    without = {k: v for k, v in FILES.items() if k not in ("hicp", "yc_9y")}
    with pytest.raises(
        ValidationError,
        match=r"\[inputs\] for asset_history: the chosen blocks need \['hicp', 'yc_9y'\]",
    ):
        validate_experiment(_config(tmp_path, inputs=without), kinds=KINDS)


def test_a_window_outside_the_data_fails(tmp_path: Path) -> None:
    config = _config(tmp_path, out="early", replace={"start = 2016-01-01": "start = 2010-01-01"})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "start 2010-01 is before the data of" in str(result.record["error"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"', "",
         "non-empty unless own_series"),
        ('"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"', '"gold"',
         "unknown building block 'gold'"),
        ('"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"',
         '"us_equity", "us_equity"', "listed twice"),
        ('"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"', "1",
         "must be a list of building blocks"),
        ('currency = "EUR"', 'currency = "eur"', "ISO code or 'native'"),
        ('currency = "EUR"', 'currency = "USD"', r"need \['us_cpi_1921'"),  # 22.2b
        ('currency = "EUR"', 'currency = "CHF"', "real terms need a price index"),
        ('currency = "EUR"', 'currency = "native"', "need blocks in one currency"),
        ("real = true", 'real = "yes"', "real"),
        ("start = 2016-01-01", "start = 2016-01-01\nend = 2015-01-01", "start must not be after"),
        ("start = 2016-01-01", "start = 2016-01-01\nweights = 1", "weights"),
    ],
)  # fmt: skip
def test_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, replace={old: new}), kinds=KINDS)


def test_euro_blocks_kept_native_can_be_real(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="native",
        inputs={k: FILES[k] for k in ("eonia", "estr", "hicp")},
        replace={
            '"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"': '"euro_cash"',
            'currency = "EUR"': 'currency = "native"',
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_example_files_are_the_same_on_every_platform(
    platform: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (CI, 2026-12-02): zipfile wrote the creating system, so Linux differed."""
    import make_example_blocks

    monkeypatch.setattr("sys.platform", platform)
    for name, content in make_example_blocks.files().items():
        assert (BLOCKS / name).read_bytes() == content, name


def test_the_example_files_are_the_generated_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import make_example_blocks

    generated = make_example_blocks.files()
    assert sorted(generated) == sorted(make_example_blocks.FILES)
    for name, content in generated.items():
        assert (BLOCKS / name).read_bytes() == content, (
            f"{name}: run uv run python scripts/make_example_blocks.py"
        )
    with zipfile.ZipFile(io.BytesIO(generated["eurofxref-hist.zip"])) as archive:
        assert archive.infolist()[0].date_time == (2026, 11, 17, 0, 0, 0)
    monkeypatch.setattr(make_example_blocks, "ROOT", tmp_path)
    monkeypatch.setattr(make_example_blocks, "OUTPUT", tmp_path / "examples" / "blocks")
    assert make_example_blocks.main([]) == 0
    assert sorted(p.name for p in (tmp_path / "examples" / "blocks").iterdir()) == sorted(
        make_example_blocks.FILES
    )
    assert "wrote 18 files" in capsys.readouterr().out
    assert make_example_blocks.main(["extra"]) == 2


OWN = """[parameters]
blocks = ["german_gov_10y"]
currency = "EUR"
real = false

[parameters.own_series.gold]
column = "GOLD"
name_en = "Gold"
name_it = "Oro"
asset_class = "gold"
returns = "total"
"""


def _own_config(
    tmp: Path,
    *,
    out: str = "own",
    mapping: str = "own_gold_mapping.toml",
    inputs: str = "",
    replace: Mapping[str, str] | None = None,
    gold: Path = BLOCKS / "own_gold.csv",
) -> Path:
    body = OWN
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    files = {"bund_9y": "bund_spot_9y.csv", "bund_10y": "bund_spot_10y.csv"}
    lines = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in files.items())
    mapping_path = mapping if "/" in mapping else (BLOCKS / mapping).as_posix()
    text = (
        '[experiment]\nname = "own"\nkind = "asset_history"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n{inputs}\n"
        f'[inputs.own_series]\ngold = "{gold.as_posix()}"\n\n'
        f'[inputs.own_series_mapping]\ngold = "{mapping_path}"\n\n{body}\n'
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"own-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_german_bonds_and_an_own_series(tmp_path: Path) -> None:
    result = run_experiment(_own_config(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "own"
    returns = pd.read_csv(out / "returns.csv", index_col=0)
    assert list(returns.columns) == ["german_gov_10y", "gold"]
    assert returns.index[0] == "2015-01-31"
    assert returns.index[-1] == "2021-11-30"  # December 2021 is cut: the file ends on the 15th
    # The gold column by hand from the file: last prices of December 2014 and January 2015.
    prices = pd.read_csv(BLOCKS / "own_gold.csv", index_col=0, parse_dates=True)["GOLD"]
    month_end = prices.groupby(pd.DatetimeIndex(prices.index).to_period("M")).last()
    assert returns.loc["2015-01-31", "gold"] == pytest.approx(
        month_end["2015-01"] / month_end["2014-12"] - 1, rel=1e-12
    )
    coverage = pd.read_csv(out / "coverage.csv", index_col=0)
    assert coverage.loc["gold", "construction"] == "owner's file"
    assert coverage.loc["gold", "sources"] == "the owner's file"
    assert coverage.loc["german_gov_10y", "first_month"] == "1972-10"
    assert coverage.loc["german_gov_10y", "sources"] == "bund_spot_9y, bund_spot_10y"
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Source: Deutsche Bundesbank" in notice
    assert "qrlab neither checks nor redistributes them" in notice
    assert "gold: the file's last month is incomplete and left out" in notice


def test_an_own_series_that_ends_at_a_month_end(tmp_path: Path) -> None:
    lines = (BLOCKS / "own_gold.csv").read_text(encoding="utf-8").splitlines()
    whole = [lines[0], *(line for line in lines[1:] if line < "2021-12")]
    assert whole[0] == "Date,GOLD"
    assert whole[-1].startswith("2021-11-30")
    gold = tmp_path / "gold.csv"
    gold.write_text("\n".join(whole) + "\n", encoding="utf-8")
    result = run_experiment(_own_config(tmp_path, gold=gold), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    notice = (tmp_path / "results" / "own" / "NOTICE.txt").read_text(encoding="utf-8")
    assert "incomplete" not in notice
    returns = pd.read_csv(tmp_path / "results" / "own" / "returns.csv", index_col=0)
    assert returns.index[-1] == "2021-11-30"


def test_an_own_series_in_dollars_needs_the_fx_rates(tmp_path: Path) -> None:
    usd = tmp_path / "gold_usd.toml"
    usd.write_text(
        (BLOCKS / "own_gold_mapping.toml")
        .read_text(encoding="utf-8")
        .replace('currency = "EUR"', 'currency = "USD"'),
        encoding="utf-8",
    )
    config = _own_config(tmp_path, out="usd", mapping=usd.as_posix())
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "the own series (in ['USD']) need ['ecb_fx']" in str(result.record["error"])
    with_fx = _own_config(
        tmp_path,
        out="usd-fx",
        mapping=usd.as_posix(),
        inputs=f'ecb_fx = "{(BLOCKS / "eurofxref-hist.zip").as_posix()}"',
    )
    assert run_experiment(with_fx, kinds=KINDS, overwrite=False).succeeded


def test_own_series_errors_at_run_time(tmp_path: Path) -> None:
    column = _own_config(tmp_path, out="col", replace={'column = "GOLD"': 'column = "SILVER"'})
    result = run_experiment(column, kinds=KINDS, overwrite=False)
    assert "column 'SILVER' is not in the mapping's ['GOLD']" in str(result.record["error"])
    total = tmp_path / "gold_total.toml"
    total.write_text(
        (BLOCKS / "own_gold_mapping.toml")
        .read_text(encoding="utf-8")
        .replace('price_type = "price"', 'price_type = "total_return"'),
        encoding="utf-8",
    )
    config = _own_config(
        tmp_path, out="tr", mapping=total.as_posix(),
        replace={'returns = "total"': 'returns = "price"'},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert 'the mapping says total return, so returns = "total"' in str(result.record["error"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[parameters.own_series.gold]", "[parameters.own_series.oro]", "need the same keys"),
        ("[parameters.own_series.gold]", "[parameters.own_series.us_equity]",
         "the name of a catalogue block"),
        ('returns = "total"', 'returns = "net"', "returns must be one of"),
        ('asset_class = "gold"', 'asset_class = "crypto"', "asset_class must be one of"),
        ('name_it = "Oro"\n', "", "name_it"),
        ('currency = "EUR"', 'currency = "native"\nreal = true', "real"),
        ('blocks = ["german_gov_10y"]', "blocks = []", "need the same keys"),
    ],
)  # fmt: skip
def test_own_series_parameters(tmp_path: Path, old: str, new: str, message: str) -> None:
    replace = {old: new}
    if new.startswith('currency = "native"'):
        replace["real = false\n"] = ""
    if new == "blocks = []":
        replace["[parameters.own_series.gold]"] = "[parameters.own_series.other]"
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_own_config(tmp_path, replace=replace), kinds=KINDS)


_GOLD_TABLE = """
[parameters.own_series.gold]
column = "GOLD"
name_en = "Gold"
name_it = "Oro"
asset_class = "gold"
returns = "total"
"""


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("own_series = 1", r"\[parameters.own_series\] must hold one table per own series"),
        ("own_series = {}", r"\[parameters.own_series\] must hold one table per own series"),
        ("own_series = { gold = 1 }", r"\[parameters.own_series.gold\] must be a table"),
    ],
)
def test_own_series_table_shape(tmp_path: Path, value: str, message: str) -> None:
    config = _own_config(tmp_path, replace={_GOLD_TABLE: f"{value}\n"})
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_an_own_series_alone_is_enough(tmp_path: Path) -> None:
    only_own = _own_config(tmp_path, replace={'blocks = ["german_gov_10y"]': "blocks = []"})
    validate_experiment(only_own, kinds=KINDS)


JST = """[parameters]
blocks = ["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita", "jst_equity_usa", "jst_bonds_usa"]
currency = "native"
real = true
"""


def _jst_config(tmp: Path, *, out: str = "jst", replace: Mapping[str, str] | None = None) -> Path:
    body = JST
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    text = (
        '[experiment]\nname = "jst"\nkind = "asset_history"\nhypothesis = "descriptive"\n\n'
        f'[inputs]\njst = "{(BLOCKS / "JSTdatasetR6.xlsx").as_posix()}"\n\n{body}\n'
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"jst-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_annual_jst_blocks_by_hand(tmp_path: Path) -> None:
    result = run_experiment(_jst_config(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "jst"
    record = _record(out)
    scalars = record["scalars"]
    assert scalars["years"]["value"] == 50.0  # type: ignore[index]
    assert scalars["first_year"]["value"] == "1901"  # type: ignore[index]
    assert scalars["last_year"]["value"] == "1950"  # type: ignore[index]
    returns = pd.read_csv(out / "returns.csv", index_col=0)
    assert returns.index[0] == "1901-12-31"
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    assert "years" in summary.columns
    for name in returns.columns:
        r = returns[name].to_numpy()
        assert summary.loc[name, "years"] == len(r)
        assert summary.loc[name, "annualised_return"] == pytest.approx(
            np.prod(1 + r) ** (1 / len(r)) - 1, rel=1e-12
        )
        assert summary.loc[name, "annualised_volatility"] == pytest.approx(
            np.std(r, ddof=1), rel=1e-12
        )
        assert summary.loc[name, "worst_12_months"] == pytest.approx(r.min())  # the worst year
    coverage = pd.read_csv(out / "coverage.csv", index_col=0, dtype=str)
    assert coverage.loc["jst_equity_ita", "interpolated_years"] == "1945"
    assert coverage.loc["jst_equity_usa", "interpolated_years"] == "none"
    assert coverage.loc["jst_bonds_ita", "first_year"] == "1901"
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in notice
    assert "jst_equity_ita: years interpolated by JST in the window: 1945." in notice
    assert "Jorda, Knoll, Kuvshinov, Schularick and Taylor (2019)" in notice


def test_a_jst_gap_stops_the_run(tmp_path: Path) -> None:
    config = _jst_config(
        tmp_path,
        out="deu",
        replace={
            '"jst_equity_ita", "jst_bonds_ita", "jst_bills_ita", "jst_equity_usa", '
            '"jst_bonds_usa"': '"jst_bonds_deu"'
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "jst_bonds_deu: no value for 1944" in str(result.record["error"])
    after = _jst_config(
        tmp_path,
        out="deu-after",
        replace={
            '"jst_equity_ita", "jst_bonds_ita", "jst_bills_ita", "jst_equity_usa", '
            '"jst_bonds_usa"': '"jst_bonds_deu"',
            "real = true\n": "real = true\nstart = 1949-01-01\n",
        },
    )
    assert run_experiment(after, kinds=KINDS, overwrite=False).succeeded


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"jst_bonds_usa"', '"jst_bonds_usa", "us_equity"', "cannot share a table"),
        ('currency = "native"', 'currency = "EUR"', "stay in their own currency"),
    ],
)
def test_jst_parameters(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_jst_config(tmp_path, replace={old: new}), kinds=KINDS)


def test_jst_blocks_and_own_series_do_not_mix(tmp_path: Path) -> None:
    config = _own_config(
        tmp_path, replace={'blocks = ["german_gov_10y"]': 'blocks = ["jst_equity_ita"]'}
    )
    with pytest.raises(ValidationError, match="cannot share a table"):
        validate_experiment(config, kinds=KINDS)


def test_a_month_still_running_is_left_out_and_named(tmp_path: Path) -> None:
    """The ECB curve files cut on 15 December 2021, as if downloaded on the 16th."""
    inputs = {}
    for years in (9, 10):
        lines = (BLOCKS / f"yc_aaa_spot_{years}y.csv").read_text(encoding="utf-8").splitlines()
        kept = [lines[0], *(x for x in lines[1:] if x.split(",")[2] <= "2021-12-15")]
        assert len(kept) < len(lines)
        path = tmp_path / f"yc_{years}y.csv"
        path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        inputs[f"yc_{years}y"] = str(path)
    replace = {
        '"us_equity", "developed_equity", "euro_gov_10y", "euro_cash"': '"euro_gov_10y"',
        "real = true": "real = false",
    }
    whole = {f"yc_{years}y": FILES[f"yc_{years}y"] for years in (9, 10)}
    records, returns = {}, {}
    for out, files in (("cut", inputs), ("whole", whole)):
        config = _config(tmp_path, out=out, inputs=files, replace=replace)
        assert main(["run", str(config)]) == 0
        records[out] = _record(tmp_path / "results" / out)
        returns[out] = pd.read_csv(tmp_path / "results" / out / "returns.csv", index_col=0)
    sentence = "2021-12 is not finished in the ECB files and is left out."
    assert sentence in str(records["cut"]["notice"])
    assert "not finished" not in str(records["whole"]["notice"])
    assert returns["cut"].index[-1] == "2021-11-30"
    pd.testing.assert_frame_equal(returns["cut"], returns["whole"].iloc[:-1])
