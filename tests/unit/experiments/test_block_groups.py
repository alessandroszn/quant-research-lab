"""The building blocks in groups, and the search over them (design note 22.9)."""

from __future__ import annotations

import pytest

from qrlab.experiments.block_groups import BlockGroup, block_groups, matches
from qrlab.experiments.guided import block_facts


def _found(text: str) -> set[str]:
    return {f.id for g in block_groups() for f in g.blocks if matches(f, g, text)}


def _group(key: str) -> BlockGroup:
    return next(g for g in block_groups() if g.id == key)


def test_every_block_is_in_exactly_one_group() -> None:
    grouped = [f.id for g in block_groups() for f in g.blocks]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {f.id for f in block_facts()}


def test_every_group_has_a_title_in_both_languages_and_blocks() -> None:
    groups = block_groups()
    for language in ("en", "it"):
        titles = [g.title(language) for g in groups]
        assert all(titles)
        assert len(set(titles)) == len(titles)
    assert all(g.blocks for g in groups)


@pytest.mark.parametrize(
    ("group", "block"),
    [
        ("world", "developed_equity"),
        ("world", "emerging_equity"),
        ("countries", "us_equity"),
        ("styles", "us_small_value"),
        ("euro_bonds", "euro_gov_10y"),
        ("other_bonds", "us_gov_10y"),
        ("linked", "us_tips_10y"),
        ("linked", "uk_linker_10y"),
        ("styles", "us_momentum"),
        ("regional_styles", "europe_quality"),
        ("industries", "us_sector_banks"),
        ("countries", "netherlands_equity"),
        ("credit", "us_corp_10y"),
        ("cash", "swiss_cash"),
        ("other", "italy_inflation"),
        ("long", "jst_equity_swe"),
        ("cash", "euro_cash"),
    ],
)
def test_where_a_block_is(group: str, block: str) -> None:
    assert block in {f.id for f in _group(group).blocks}


def test_kinds_of_asset_do_not_mix() -> None:
    expected = {"world": "equity", "countries": "equity", "styles": "equity",
                "regional_styles": "equity", "credit": "credit", "industries": "equity",
                "euro_bonds": "government_bond",
                "other_bonds": "government_bond", "linked": "inflation_linked",
                "cash": "cash"}  # fmt: skip
    for key, asset_class in expected.items():
        assert {f.asset_class for f in _group(key).blocks} == {asset_class}, key
    assert {f.currency for f in _group("euro_bonds").blocks} == {"EUR"}
    assert "EUR" not in {f.currency for f in _group("other_bonds").blocks}


def test_a_monthly_portfolio_is_not_offered_annual_series_or_inflation() -> None:
    monthly = {f.id for g in block_groups(monthly=True) for f in g.blocks}
    assert monthly
    assert not {b for b in monthly if b.startswith("jst_")}
    by_id = {f.id: f for f in block_facts()}
    assert {by_id[b].asset_class for b in monthly} == {
        "equity", "government_bond", "credit", "inflation_linked", "gold", "cash"
    }  # fmt: skip
    assert not {b for b in monthly if b.endswith("_inflation")}  # an index nobody holds
    annual = {f.id for f in block_facts() if f.id.startswith("jst_")}
    assert annual == {f.id for f in _group("long").blocks}


def test_the_easy_version_keeps_its_short_list() -> None:
    """The 64 monthly blocks it had before design note 22.16, in the same groups."""
    easy = {f.id for g in block_groups(monthly=True, easy=True) for f in g.blocks}
    everything = {f.id for g in block_groups(monthly=True) for f in g.blocks}
    assert easy < everything
    assert len(easy) == 85 - 18 - 3  # without the annual series and three price indices
    assert {"us_equity", "japan_equity", "canada_equity", "us_small_value", "euro_cash"} <= easy
    assert not easy & {"japan_equity_1975", "sweden_equity", "us_momentum", "swiss_cash"}
    assert "regional_styles" not in {g.id for g in block_groups(monthly=True, easy=True)}


def test_the_search_works_in_both_languages_whatever_accents_and_capitals() -> None:
    assert "developed_equity" in _found("SVILUPPATI")
    assert "developed_equity" in _found("developed")
    assert _found("liquidita euro") == _found("Liquidità EUR") != set()
    assert "euro_cash" in _found("liquidita euro")
    assert "us_gov_10y" in _found("us_gov")


def test_every_word_must_match_and_blank_matches_everything() -> None:
    assert _found("  ") == {f.id for f in block_facts()}
    both = _found("usd cash")
    assert both <= _found("usd") & _found("cash")
    assert _found("developed zzz") == set()
