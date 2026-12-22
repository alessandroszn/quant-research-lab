"""Hedged blocks and swaps in the labs' kinds (design note 22.8), on synthetic files."""

from __future__ import annotations

import io
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from qrlab.blocks import Hedge, block_returns
from qrlab.core.errors import ValidationError
from qrlab.data.federal_reserve import US_CURVE_MATURITIES
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
MONTHLY = {
    "kf_us": "F-F_Research_Data_Factors_CSV.zip",
    "kf_developed": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
    "yc_9y": "yc_aaa_spot_9y.csv",
    "yc_10y": "yc_aaa_spot_10y.csv",
}
HISTORY = """[parameters]
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = false
capital_gains_tax = 0.26
initial_value = 10000

[parameters.weights]
developed_equity = 0.6
euro_gov_10y = 0.4

[parameters.policy]
type = "calendar"
every = 12

[parameters.costs]
proportional = 0.001
fixed = 0.0
"""
HEDGING = """
[parameters.hedging]
blocks = ["developed_equity"]
ratio = 1.0
cost = 0.001
"""


def _config(
    tmp: Path, kind: str, body: str, *, out: str, inputs: Mapping[str, Path] | None = None
) -> Path:
    files = {k: BLOCKS / v for k, v in MONTHLY.items()} if inputs is None else inputs
    lines = "\n".join(f'{k} = "{v.as_posix()}"' for k, v in files.items())
    text = (
        f'[experiment]\nname = "lab"\nkind = "{kind}"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[dict[str, pd.DataFrame], Mapping[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    tables = {f.stem: pd.read_csv(f, index_col=0) for f in result.output_dir.glob("*.csv")}
    return tables, result.record


# --- history_lab ---------------------------------------------------------------------------


def test_a_hedged_block_through_history(tmp_path: Path) -> None:
    tables, record = _run(_config(tmp_path, "history_lab", HISTORY + HEDGING, out="hedged"))
    hedging = tables["hedging"]
    assert hedging.index.tolist() == ["developed_equity"]
    row = hedging.loc["developed_equity"]
    assert row["cost"] == pytest.approx(0.001)
    # The table's parts are the library's, over the run's months.
    datasets = {d: b.load(BLOCKS / MONTHLY[b.INPUT_OF[d]], d) for d in b.INPUTS.values()
                if b.INPUT_OF[d] in MONTHLY}  # fmt: skip
    history = block_returns(["developed_equity", "euro_gov_10y"], datasets, currency="EUR",
                            real=False, hedged={"developed_equity": Hedge(1.0, 0.001)})  # fmt: skip
    parts = history.hedges["developed_equity"]
    assert row["months"] == len(parts) == len(tables["path"]) - 1
    assert row["forward_premium"] == pytest.approx(parts["forward_premium"].mean() * 12)
    assert row["hedge_result"] == pytest.approx(parts["hedge_result"].mean() * 12)
    assert "Hedged blocks" in str(record["notice"])


def test_a_zero_hedge_changes_nothing(tmp_path: Path) -> None:
    today, _ = _run(_config(tmp_path, "history_lab", HISTORY, out="today"))
    none, _ = _run(
        _config(
            tmp_path,
            "history_lab",
            HISTORY + HEDGING.replace("ratio = 1.0", "ratio = 0.0"),
            out="none",
        )
    )
    assert len(today["path"]) == len(none["path"])  # the cash blocks cover the same months
    pd.testing.assert_frame_equal(today["summary"], none["summary"], rtol=1e-12)
    hedged, _ = _run(_config(tmp_path, "history_lab", HISTORY + HEDGING, out="full"))
    assert not hedged["summary"].equals(today["summary"])


# --- backtest_lab --------------------------------------------------------------------------

BACKTEST = """[parameters]
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = false
decide_every = 1
execution_lag = 1
capital_gains_tax = 0.26
initial_value = 10000

[parameters.strategies.mix]
rule = "fixed"

[parameters.strategies.mix.weights]
developed_equity = 0.6
euro_gov_10y = 0.4

[parameters.policy]
type = "calendar"
every = 12

[parameters.costs]
proportional = 0.001
fixed = 0.0
"""


def test_a_hedged_block_in_the_backtest_lab(tmp_path: Path) -> None:
    tables, record = _run(_config(tmp_path, "backtest_lab", BACKTEST + HEDGING, out="bt"))
    assert tables["hedging"].index.tolist() == ["developed_equity"]
    assert "Hedged blocks" in str(record["notice"])
    plain, _ = _run(_config(tmp_path, "backtest_lab", BACKTEST, out="bt_plain"))
    assert not tables["summary"].equals(plain["summary"])


# --- shock_lab -----------------------------------------------------------------------------


def _us_curve(tmp: Path, rate: float = 3.0) -> Path:
    """Return a Federal Reserve curve file, flat at ``rate`` % on three October days."""
    preamble = [
        '"Note: This is not an official Federal Reserve statistical release."', "",
        "Series,Compounding Convention,Mnemonic(s)",
        "Zero-coupon yield,Continuously Compounded,SVENYXX",
        "Par yield,Coupon-Equivalent,SVENPYXX", "Parameters,N/A,BETA0 to TAU2", "",
    ]  # fmt: skip
    columns = ["Date", "BETA0", *(f"SVENY{m:02d}" for m in US_CURVE_MATURITIES), "TAU2"]
    rows = [",".join([day, "3.9", *([f"{rate:.4f}"] * 30), "-999.99"])
            for day in ("2026-10-28", "2026-10-29", "2026-10-30")]  # fmt: skip
    path = tmp / "feds200628.csv"
    path.write_text("\r\n".join([*preamble, ",".join(columns), *rows, ""]), encoding="utf-8")
    return path


SHOCKS = """[parameters]
blocks = ["us_gov_10y"]
currency = "USD"
value = 100000

[parameters.candidates.bonds]
us_gov_10y = 1.0

[parameters.shocks.up]
rates_bp = 100

[parameters.shocks.down]
rates_bp = -100

[parameters.shocks.stocks]
blocks = { us_gov_10y = 0.0 }

[[parameters.swaps]]
name = "payer_10y"
curve = "us"
as_of = 2026-10-31
maturity = 10
side = "payer"
notional = 0.5
"""


def test_example_b_of_the_note_in_the_shock_lab(tmp_path: Path) -> None:
    config = _config(tmp_path, "shock_lab", SHOCKS, out="swap",
                     inputs={"us_curve": _us_curve(tmp_path)})  # fmt: skip
    tables, record = _run(config)
    shocks = tables["shocks"].set_index("shock")
    assert shocks.loc["up", "nominal_return"] == pytest.approx(-0.053332393, abs=1e-9)
    assert shocks.loc["down", "nominal_return"] == pytest.approx(0.059169298, abs=1e-9)
    assert shocks.loc["stocks", "nominal_return"] == 0.0
    swaps = tables["swaps"]
    assert swaps.loc["payer_10y", "day"] == "2026-10-30"
    assert swaps.loc["payer_10y", "par_rate"] == pytest.approx(0.030454534, abs=1e-9)
    assert swaps.loc["payer_10y", "value"] == pytest.approx(0.0, abs=1e-15)
    parts = tables["contributions"]
    up = parts[(parts["shock"] == "up")].set_index("block")
    assert up.loc["payer_10y", "contribution"] == pytest.approx(0.5 * 0.083660378, abs=1e-9)
    assert up.loc["payer_10y", "shocked_return"] == pytest.approx(0.083660378, abs=1e-9)
    sums = parts.groupby("shock")["contribution"].sum()
    assert sums["up"] == pytest.approx(shocks.loc["up", "nominal_return"], abs=1e-15)
    coverage = tables["coverage"]
    swap_rows = coverage[coverage["block"] == "payer_10y"].set_index("shock")
    assert bool(swap_rows.loc["up", "shocked"])
    assert not bool(swap_rows.loc["stocks", "shocked"])
    assert "swap spread is missing" in str(record["notice"])
    assert "curve_check" not in tables


def test_an_off_market_swap_has_a_value_that_is_not_a_return(tmp_path: Path) -> None:
    body = SHOCKS.replace("notional = 0.5\n", "notional = 0.5\nfixed_rate = 0.02\n")
    config = _config(tmp_path, "shock_lab", body, out="off",
                     inputs={"us_curve": _us_curve(tmp_path)})  # fmt: skip
    tables, _ = _run(config)
    assert tables["swaps"].loc["payer_10y", "value"] == pytest.approx(0.5 * 0.088972785, abs=1e-9)
    assert tables["shocks"].set_index("shock").loc["stocks", "nominal_return"] == 0.0


HEDGED_SHOCK = """[parameters]
blocks = ["us_equity", "euro_gov_10y"]
currency = "EUR"
value = 100000

[parameters.candidates.mix]
us_equity = 0.6
euro_gov_10y = 0.4

[parameters.shocks.crash]
equity = -0.2
currencies = { USD = -0.1 }

[parameters.hedging]
blocks = ["us_equity"]
ratio = 0.5
"""


def test_a_hedged_block_in_the_shock_lab(tmp_path: Path) -> None:
    tables, record = _run(_config(tmp_path, "shock_lab", HEDGED_SHOCK, out="hedge", inputs={}))
    parts = tables["contributions"].set_index("block")
    # (1 - 0.2)(1 - 0.1) - 1 - 0.5 * (-0.1) = -0.23
    assert parts.loc["us_equity", "shocked_return"] == pytest.approx(-0.23, abs=1e-15)
    coverage = tables["coverage"].set_index("block")
    assert "hedged at 50%" in str(coverage.loc["us_equity", "note"])
    assert "lose the stated share" in str(record["notice"])


# --- refusals ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "body", "message"),
    [
        ("history_lab", HISTORY + HEDGING.replace('"developed_equity"]', '"euro_gov_10y"]'),
         "published in EUR"),
        ("history_lab", HISTORY + HEDGING.replace("ratio = 1.0", "ratio = 1.5"),
         "hedging.ratio must be between 0 and 1"),
        ("history_lab", HISTORY + HEDGING.replace('"developed_equity"]', '"us_equity"]'),
         "among the chosen blocks"),
        ("history_lab", HISTORY.replace('currency = "EUR"', 'currency = "SEK"') + HEDGING,
         "no cash block in SEK"),
        ("shock_lab", SHOCKS.replace('curve = "us"', 'curve = "euro_aaa"'),
         "is in EUR and the portfolio in USD"),
        ("shock_lab", SHOCKS.replace("maturity = 10", "maturity = 40"), "1 to 30 years"),
        ("shock_lab", SHOCKS.replace('side = "payer"', 'side = "buyer"'), "payer"),
        ("shock_lab", SHOCKS.replace('curve = "us"\nas_of = 2026-10-31',
                                     'curve = "eiopa_euro"'), "needs as_of"),
        ("shock_lab", SHOCKS.replace('name = "payer_10y"', 'name = "us_gov_10y"'),
         "named like a block"),
        ("shock_lab", SHOCKS + "\n[parameters.swaps.x]\n", "swaps"),
    ],
)  # fmt: skip
def test_settings_that_cannot_be_modelled_are_refused(
    tmp_path: Path, kind: str, body: str, message: str
) -> None:
    (tmp_path / "x.csv").write_text("not read", encoding="utf-8")
    inputs = {**{k: BLOCKS / v for k, v in MONTHLY.items()}, "us_curve": tmp_path / "x.csv"}
    config = _config(tmp_path, kind, body, out="bad", inputs=inputs)
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_a_swap_needs_its_curve_file(tmp_path: Path) -> None:
    config = _config(tmp_path, "shock_lab", SHOCKS, out="nofile", inputs={})
    with pytest.raises(ValidationError, match=r"the swaps' curves need \['us_curve'\]"):
        validate_experiment(config, kinds=KINDS)


def test_reverse_stress_tests_do_not_see_swaps(tmp_path: Path) -> None:
    body = SHOCKS.replace(
        "[[parameters.swaps]]",
        "[parameters.history]\nwindow_start = 2010-01-01\nwindow_end = 2020-12-31\n\n"
        "[parameters.reverse]\nlosses = [0.1]\nhorizon_periods = 12\n\n[[parameters.swaps]]",
    )
    config = _config(tmp_path, "shock_lab", body, out="rev", inputs={})
    with pytest.raises(ValidationError, match="reverse stress tests do not see swaps"):
        validate_experiment(config, kinds=KINDS)


# --- EIOPA's curve and curve_check ---------------------------------------------------------


def _ecb_files(tmp: Path, rate: float) -> dict[str, Path]:
    """Return thirty ECB AAA spot files, flat at ``rate`` % on two October days."""
    head = "KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MEASURE,UNIT,UNIT_MULT,UNIT_INDEX_BASE"
    out = {}
    for years in range(1, 31):
        key = f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{years}Y"
        rows = [f"{key},X,{day},{rate:.6f},A,,PCPA,0," for day in ("2026-10-29", "2026-10-30")]
        path = tmp / f"yc_aaa_spot_{years}y.csv"
        path.write_text("\n".join([head, *rows, ""]), encoding="utf-8")
        out[f"yc_{years}y"] = path
    return out


def _eiopa_file(tmp: Path, rate: float) -> Path:
    """Return an EIOPA ZIP for 2026-10-31, flat at ``rate`` annually compounded."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "RFR_spot_no_VA"
    sheet.append([None])
    sheet.append([None, "Main menu", "Euro"])
    sheet.append([None, None, "EUR_31_10_2026_SWP_LLP_20_EXT_40_UFR_3.30"])
    for key, value in (("Coupon_freq", 1), ("LLP", 20), ("CRA", 10)):
        sheet.append([None, key, value])
    for years in range(1, 151):
        sheet.append([None, years, rate])
    workbook = io.BytesIO()
    book.save(workbook)
    path = tmp / "EIOPA_RFR_20261031.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("EIOPA_RFR_20261031_Term_Structures.xlsx", workbook.getvalue())
    return path


EIOPA_SHOCKS = """[parameters]
blocks = ["euro_gov_10y"]
currency = "EUR"
value = 100000

[parameters.candidates.bonds]
euro_gov_10y = 1.0

[parameters.shocks.up]
rates_bp = 100

[[parameters.swaps]]
name = "payer_10y"
curve = "eiopa_euro"
as_of = 2026-10-31
maturity = 10
side = "payer"
notional = 1.0
"""


def test_a_swap_on_eiopas_curve_and_its_check_against_the_ecb(tmp_path: Path) -> None:
    inputs = {**_ecb_files(tmp_path, 3.0), "eiopa_curve": _eiopa_file(tmp_path, 0.035)}
    tables, record = _run(_config(tmp_path, "shock_lab", EIOPA_SHOCKS, out="eiopa",
                                  inputs=inputs))  # fmt: skip
    swaps = tables["swaps"]
    # A flat annually compounded 3.5 % is a flat continuous ln(1.035): its par rate is 3.5 %.
    assert swaps.loc["payer_10y", "par_rate"] == pytest.approx(0.035, abs=1e-12)
    assert swaps.loc["payer_10y", "day"] == "2026-10-31"
    check = tables["curve_check"]
    assert check.index.tolist() == [2, 5, 10, 20]
    assert check["eiopa_par_rate"].tolist() == pytest.approx([0.035] * 4, abs=1e-12)
    assert check["ecb_aaa_par_rate"].tolist() == pytest.approx([math.exp(0.03) - 1] * 4)
    assert check.loc[10, "difference"] == pytest.approx(0.035 - math.expm1(0.03), abs=1e-12)
    assert check.loc[10, "ecb_day"] == "2026-10-30"
    assert record["outputs"]["curve_check.csv"]["tag"] == "descriptive"
