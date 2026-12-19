"""A price or holdings mapping may name the source of its files (design note 15.3).

The key is optional: without it a mapping reads exactly as before. With it, the mapping carries
the source's record, which the runs put in the file's provenance.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data import HAND_SOURCES, load_csv_mapping
from qrlab.instruments import load_holdings_mapping

ROOT = Path(__file__).parents[3]
MAPPINGS = ROOT / "configs/csv_mappings"
PRICES = MAPPINGS / "example_prices.toml"
HOLDINGS = MAPPINGS / "example_holdings.toml"


def _with(tmp: Path, original: Path, line: str) -> Path:
    """Copy a mapping with ``line`` put first, where a top-level key belongs."""
    path = tmp / original.name
    path.write_text(line + "\n" + original.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def test_a_price_mapping_without_a_source_has_none() -> None:
    assert load_csv_mapping(PRICES).source is None


def test_a_price_mapping_names_its_source(tmp_path: Path) -> None:
    mapping = load_csv_mapping(_with(tmp_path, PRICES, 'source = "amundi"'))
    assert mapping.source is HAND_SOURCES["amundi"]


def test_a_price_mapping_with_a_source_reads_the_same_file(tmp_path: Path) -> None:
    plain = load_csv_mapping(PRICES)
    named = load_csv_mapping(_with(tmp_path, PRICES, 'source = "euronext"'))
    assert named.columns == plain.columns
    assert named.currency == plain.currency
    assert named.date_format == plain.date_format


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('source = "yahoo"', "unknown source 'yahoo'"),
        ('source = "Amundi"', "unknown source 'Amundi'"),
        ("source = 3", "source must be text"),
    ],
)
def test_a_price_mapping_refuses_a_bad_source(tmp_path: Path, line: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        load_csv_mapping(_with(tmp_path, PRICES, line))


def test_a_holdings_mapping_without_a_source_has_none() -> None:
    assert load_holdings_mapping(HOLDINGS).source is None


def test_a_holdings_mapping_names_its_source(tmp_path: Path) -> None:
    mapping = load_holdings_mapping(_with(tmp_path, HOLDINGS, 'source = "invesco"'))
    assert mapping.source is HAND_SOURCES["invesco"]


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('source = "morningstar"', "unknown source 'morningstar'"),
        ("source = true", "source must be text"),
    ],
)
def test_a_holdings_mapping_refuses_a_bad_source(tmp_path: Path, line: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        load_holdings_mapping(_with(tmp_path, HOLDINGS, line))


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("vanguard_prices_market_eur.toml", "vanguard"),
        ("vanguard_prices_nav_usd.toml", "vanguard"),
        ("ishares_nav.toml", "ishares"),
        ("euronext_prices.toml", "euronext"),
    ],
)
def test_the_shipped_price_mappings_name_their_source(name: str, key: str) -> None:
    assert load_csv_mapping(MAPPINGS / name).source is HAND_SOURCES[key]


@pytest.mark.parametrize(
    ("name", "key"),
    [("vanguard_holdings.toml", "vanguard"), ("ishares_holdings_it.toml", "ishares")],
)
def test_the_shipped_holdings_mappings_name_their_source(name: str, key: str) -> None:
    assert load_holdings_mapping(MAPPINGS / name).source is HAND_SOURCES[key]


def test_the_example_mappings_name_no_source() -> None:
    assert load_csv_mapping(PRICES).source is None
    for name in ("prices_mapping", "prices_usd_mapping", "tracking_world_mapping"):
        assert load_csv_mapping(ROOT / f"examples/data/{name}.toml").source is None, name
