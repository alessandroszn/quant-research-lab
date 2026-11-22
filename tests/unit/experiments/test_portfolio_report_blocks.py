"""The portfolio report's ``blocks`` input (design note 15.2), with hand values.

The full synthetic example on 2026-03-31, at 1.25 USD per EUR (``examples/data/fx_example.zip``):

- the world fund: 100 units bought, 50 sold, 50 x 54 EUR = 2,700 EUR;
- the US fund: 10 x 101 USD = 1,010 USD = 808 EUR;
- cash: 11,778 EUR, and 245 USD = 196 EUR (the broker charges the US fund's 2.00 fee in EUR:
  10,000 - 5,010 + 5,000 - 1,000 - 2 + 100 + 2,690 = 11,778; 1,240 - 1,000 + 5 = 245);
- total 2,700 + 808 + 11,778 + 196 = 15,482 EUR.

Mapping the world fund to developed_equity, the US fund to us_equity and both cash currencies
to euro_cash: developed_equity 2,700 / 15,482, us_equity 808 / 15,482, euro_cash 11,974 /
15,482. The value-weighted TER: (2,700 x 0.0020 + 808 x 0.0010) / 15,482 = 6.208 / 15,482.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd
import pytest
import tomli_w

from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_portfolio_report_blocks.toml"
WORLD, US = "IE0000000012", "US0000001000"
TOTAL = 15482.0


def _config(tmp: Path, *, mapping: str | None = None, instruments: str | None = None) -> Path:
    """Write the example config with absolute inputs, an output under ``tmp`` and changes."""
    raw = tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))
    base = EXAMPLE.parent

    def absolute(value: object) -> object:
        if isinstance(value, dict):
            return {k: absolute(v) for k, v in value.items()}
        return (base / str(value)).resolve().as_posix()

    raw["inputs"] = {k: absolute(v) for k, v in raw["inputs"].items()}
    if mapping is not None:
        (tmp / "blocks.toml").write_text(mapping, encoding="utf-8")
        raw["inputs"]["blocks"] = (tmp / "blocks.toml").as_posix()
    if instruments is not None:
        (tmp / "instruments.toml").write_text(instruments, encoding="utf-8")
        raw["inputs"]["instruments"] = (tmp / "instruments.toml").as_posix()
    raw["output"] = {"directory": (tmp / "out").as_posix()}
    path = tmp / "report.toml"
    path.write_text(tomli_w.dumps(raw), encoding="utf-8")
    return path


def _run(config: Path) -> tuple[dict[str, object], Path]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    return dict(result.record), result.output_dir


def _table(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", keep_default_na=False)


def test_block_weights_by_hand(tmp_path: Path) -> None:
    record, out = _run(_config(tmp_path))
    assert record["status"] == "success", record["error"]
    scalars = record["scalars"]
    assert scalars["end_value"]["value"] == pytest.approx(TOTAL, abs=1e-9)  # type: ignore[index]
    weights = _table(out, "block_weights").set_index("block")
    assert list(weights.index) == ["us_equity", "developed_equity", "euro_cash", "(unmapped)"]
    assert weights["weight"].to_dict() == pytest.approx(
        {
            "us_equity": 808 / TOTAL,
            "developed_equity": 2700 / TOTAL,
            "euro_cash": 11974 / TOTAL,
            "(unmapped)": 0.0,
        },
        abs=1e-15,
    )
    assert weights["value"].to_dict() == pytest.approx(
        {"us_equity": 808.0, "developed_equity": 2700.0, "euro_cash": 11974.0, "(unmapped)": 0.0},
        abs=1e-9,
    )
    assert weights["weight"].sum() == pytest.approx(1.0, abs=1e-15)
    rows = _table(out, "block_mapping")
    assert rows[["holding", "kind", "value", "block"]].to_numpy().tolist() == [
        [WORLD, "fund", 2700.0, "developed_equity"],
        [US, "fund", 808.0, "us_equity"],
        ["EUR", "cash", 11778.0, "euro_cash"],
        ["USD", "cash", 196.0, "euro_cash"],
    ]
    assert _table(out, "block_unmapped").empty
    assert scalars["block_mapped_share"]["value"] == pytest.approx(1.0, abs=1e-15)  # type: ignore[index]
    assert scalars["block_fund_ter"]["value"] == pytest.approx(6.208 / TOTAL, abs=1e-18)  # type: ignore[index]
    for name in ("block_mapping", "block_weights", "block_unmapped", "block_suggestions",
                 "block_left_out"):  # fmt: skip
        assert record["outputs"][f"{name}.csv"]["tag"] == "descriptive"  # type: ignore[index]
    assert "approximation the owner chooses" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_suggestions_and_what_is_left_out(tmp_path: Path) -> None:
    _, out = _run(_config(tmp_path))
    suggestions = _table(out, "block_suggestions").set_index("holding")
    assert suggestions["suggestion"].to_dict() == {
        WORLD: "developed_equity", US: "us_equity", "EUR": "euro_cash", "USD": "none",
    }  # fmt: skip
    assert suggestions["agrees"].to_dict() == {WORLD: "yes", US: "yes", "EUR": "yes", "USD": ""}
    left_out = _table(out, "block_left_out")
    items = left_out.groupby("holding")["item"].apply(list).to_dict()
    assert items == {
        WORLD: ["costs", "tracking", "index"],
        US: ["costs", "tracking", "index", "distributions"],  # a distributing fund
        "USD": ["currency"],  # USD cash on a EUR block
    }


def test_an_unmapped_fund_is_listed_never_dropped(tmp_path: Path) -> None:
    mapping = "[IE0000000012]\ndeveloped_equity = 1.0\n\n[cash]\nEUR = { euro_cash = 1.0 }\n"
    record, out = _run(_config(tmp_path, mapping=mapping))
    assert record["status"] == "success", record["error"]
    weights = _table(out, "block_weights").set_index("block")["weight"]
    assert weights["(unmapped)"] == pytest.approx((808 + 196) / TOTAL, abs=1e-15)
    assert weights.sum() == pytest.approx(1.0, abs=1e-15)
    unmapped = _table(out, "block_unmapped")
    assert unmapped[["holding", "kind", "status", "value"]].to_numpy().tolist() == [
        [US, "fund", "not_mapped", 808.0],
        ["USD", "cash", "not_mapped", 196.0],
    ]
    assert record["scalars"]["block_mapped_share"]["value"] == pytest.approx(  # type: ignore[index]
        (2700 + 11778) / TOTAL, abs=1e-15
    )
    suggestions = _table(out, "block_suggestions").set_index("holding")
    assert suggestions.loc[US, "typed"] == ""
    assert suggestions.loc[US, "agrees"] == ""


def test_a_fund_not_in_the_instruments_file(tmp_path: Path) -> None:
    """The US fund missing from the master data: no suggestion, no TER, its items unknown."""
    instruments = (ROOT / "examples" / "data" / "instruments.toml").read_text(encoding="utf-8")
    record, out = _run(_config(tmp_path, instruments=instruments))
    assert record["status"] == "success", record["error"]
    suggestions = _table(out, "block_suggestions").set_index("holding")
    assert suggestions.loc[US, "suggestion"] == "none"
    assert suggestions.loc[US, "reason"] == "not in the instruments file"
    assert suggestions.loc[US, "name"] == ""
    left_out = _table(out, "block_left_out")
    assert left_out.loc[left_out["holding"] == US, "item"].tolist() == ["master_data"]
    assert "block_fund_ter" not in record["scalars"]  # type: ignore[operator]


def test_a_fund_not_in_the_instruments_file_and_not_mapped(tmp_path: Path) -> None:
    instruments = (ROOT / "examples" / "data" / "instruments.toml").read_text(encoding="utf-8")
    mapping = "[IE0000000012]\ndeveloped_equity = 1.0\n"
    record, out = _run(_config(tmp_path, mapping=mapping, instruments=instruments))
    assert record["status"] == "success", record["error"]
    left_out = _table(out, "block_left_out")
    assert US not in left_out["holding"].tolist()


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ("[IE0000000012]\ndeveloped_equity = 0.9\nemerging_equity = 0.2\n", "add up to 1.1"),
        ("[IE0000000013]\ndeveloped_equity = 1.0\n", "invalid ISIN"),
        ("[IE0000000012]\nworld_equity = 1.0\n", "world_equity"),
        ("not = [toml", "cannot be read as TOML"),
    ],
)
def test_a_wrong_blocks_file_fails_the_run(tmp_path: Path, mapping: str, message: str) -> None:
    record, _ = _run(_config(tmp_path, mapping=mapping))
    assert record["status"] == "failure"
    assert message in str(record["error"])


def test_a_single_stock_counts_at_zero_in_the_ter(tmp_path: Path) -> None:
    """The US holding as a stock: no TER (2,700 x 0.0020 / 15,482), one item left out."""
    text = (ROOT / "examples" / "data" / "instruments_full.toml").read_text(encoding="utf-8")
    world, us = text.split("[US0000001000]")
    us = (
        us.replace('instrument_type = "etf"', 'instrument_type = "stock"')
        .replace('replication = "physical_full"', 'replication = "unknown"')
        .replace('distribution = "distributing"', 'distribution = "unknown"')
        .replace('ter = "0.0010"', 'ter = "unknown"')
    )
    record, out = _run(_config(tmp_path, instruments=world + "[US0000001000]" + us))
    assert record["status"] == "success", record["error"]
    assert record["scalars"]["block_fund_ter"]["value"] == pytest.approx(  # type: ignore[index]
        5.4 / TOTAL, abs=1e-18
    )
    left_out = _table(out, "block_left_out")
    assert left_out.loc[left_out["holding"] == US, "item"].tolist() == ["single_security"]
