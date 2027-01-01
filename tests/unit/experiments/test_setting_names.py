"""Every setting, choice, input and section has a plain name in both languages (22.10a)."""

from __future__ import annotations

import pytest

from qrlab.blocks import CATALOGUE
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._economy_files import INDICATORS
from qrlab.experiments.kinds._strategy_schema import RULES
from qrlab.experiments.schema import Field, FieldKind, Help, KindSchema
from qrlab.experiments.setting_names import (
    CHOICE_HELP,
    CHOICES,
    INPUTS,
    NAMES,
    SECTION_TITLES,
    SECTIONS,
    all_settings,
    choice_help,
    choice_name,
    find_settings,
    input_name,
    is_percent,
    section_title,
    sections,
    setting_name,
)

KIND_NAMES = sorted(KINDS)
EPISODES = {"crash_1929", "oil_1973", "crash_1987", "dotcom_2000", "gfc_2007", "euro_2011",
            "covid_2020", "rates_2022", "war_1914", "war_1939", "inflation_1973",
            "japan_1990"}  # fmt: skip
"""Named by :mod:`qrlab.blocks` itself, as the blocks are."""


def _schema(kind: str) -> KindSchema:
    schema = KINDS[kind].schema
    assert schema is not None
    return schema


@pytest.mark.parametrize("kind", KIND_NAMES)
def test_every_top_level_key_is_in_exactly_one_section(kind: str) -> None:
    schema = _schema(kind)
    keys = [key for section in sections(kind, schema) for key in section.keys]
    expected = ["experiment", "output", *(f.key for f in schema.parameters)]
    expected += ["inputs"] if schema.inputs else []
    assert sorted(keys) == sorted(expected)
    ids = [section.id for section in sections(kind, schema)]
    assert len(ids) == len(set(ids))
    assert ids[-1] == "run"
    assert set(ids) <= set(SECTION_TITLES)


@pytest.mark.parametrize("kind", KIND_NAMES)
def test_every_setting_has_a_name(kind: str) -> None:
    unnamed = [".".join(f.path) for f in all_settings(kind, _schema(kind))
               if f.en == f.path[-1] and f.path[-1] not in NAMES]  # fmt: skip
    assert unnamed == []


@pytest.mark.parametrize("kind", KIND_NAMES)
def test_names_next_to_each_other_differ(kind: str) -> None:
    """Two settings of one table never read the same."""
    seen: dict[tuple[tuple[str, ...], str, str], str] = {}
    for fact in all_settings(kind, _schema(kind)):
        for language in ("en", "it"):
            where = (fact.path[:-1], language, fact.name(language))
            assert seen.setdefault(where, fact.path[-1]) == fact.path[-1], where


def test_every_choice_has_a_name() -> None:
    unnamed = set()
    for kind in KIND_NAMES:
        for fact in all_settings(kind, _schema(kind)):
            spec = fact.spec
            choices = spec.choices or (spec.item.choices if spec.item is not None else ())
            for value in choices:
                known = value in CATALOGUE or value in EPISODES
                if choice_name(fact.path, value, "en") == value and value not in CHOICES:
                    unnamed.add(("" if known else ".".join(fact.path)) + f"={value}")
    assert {name for name in unnamed if not name.startswith("=")} == set()


def test_every_input_has_a_name() -> None:
    for kind in KIND_NAMES:
        for spec in _schema(kind).inputs:
            for language in ("en", "it"):
                assert input_name(spec.name, language) != spec.name, (kind, spec.name)
    assert input_name("kf_us", "en") == "US stock market and factors (Kenneth R. French)"
    assert input_name("returns", "it") == "Rendimenti degli attivi"
    assert input_name("unknown", "en") == "unknown"


def test_no_name_is_left_over() -> None:
    """A name whose key no schema has any more is a mistake."""
    ends = {"experiment.name", "experiment.hypothesis", "experiment.seed", "output.directory"}
    values = {""}
    inputs = set()
    for kind in KIND_NAMES:
        for fact in all_settings(kind, _schema(kind)):
            for start in range(len(fact.path)):
                end = ".".join(fact.path[start:])
                ends |= {end, f"{kind}:{end}"}
                spec = fact.spec
                for value in spec.choices or (spec.item.choices if spec.item else ()):
                    values |= {value, f"{end}={value}"}
        inputs |= {spec.name for spec in _schema(kind).inputs}
    # Each indicator of the economy has its own lines; the walk above meets the first one's.
    values |= {f"series.lines={line}" for spec in INDICATORS.values() for line in spec.lines}
    assert sorted(set(NAMES) - ends) == []
    assert sorted(set(CHOICES) - values) == []
    assert sorted(set(CHOICE_HELP) - values) == []
    assert sorted(set(INPUTS) - inputs) == []
    assert set(SECTIONS) == set(KIND_NAMES)
    used = {s.id for kind in KIND_NAMES for s in SECTIONS[kind]}
    assert sorted(set(SECTION_TITLES) - used) == []


def test_names_read_well() -> None:
    for table in (NAMES, CHOICES, INPUTS, SECTION_TITLES):
        for key, pair in table.items():
            assert len(pair) == 2, key
            for text in pair:
                assert text == text.strip() != "", key
                assert "_" not in text, key
                assert len(text) <= 48, (key, text, len(text))


def test_the_longest_match_wins() -> None:
    assert setting_name("backtest", ("strategy", "name"), "en") == "Rule"
    assert setting_name("option_pricing", ("contracts", "name"), "en") == "Name"
    assert setting_name("hedging_lab", ("position",), "it") == "Vendi o compri l'opzione"
    assert setting_name("option_pricing", ("position",), "it") == "Posizione"
    assert setting_name("risk_report", ("regimes",), "en") == "Calm and turbulent periods"
    assert setting_name("risk_report", ("regimes", "regimes"), "en") == "Number of regimes"
    assert setting_name("any", ("brand_new",), "en") == "brand_new"
    assert choice_name(("policy", "type"), "buy_and_hold", "en") == "Never"
    assert choice_name(("strategy", "name"), "buy_and_hold", "en") == "Buy and hold"
    assert choice_name(("x",), "brand_new", "it") == "brand_new"
    assert section_title("run", "it") == "Nome e risultati"


def test_every_rule_of_a_backtest_is_explained() -> None:
    for rule in RULES:
        en, it = (choice_help(("strategies", "rule"), rule, x) for x in ("en", "it"))
        assert en.endswith(".")
        assert it.endswith(".")
        assert en != it
    assert choice_help(("method",), "nothing", "en") == ""


def test_percentages() -> None:
    facts = {(k, f.path): f for k in KIND_NAMES for f in all_settings(k, _schema(k))}
    tax = facts[("backtest", ("capital_gains_tax",))]
    assert is_percent(tax.path, tax.spec)
    variance = facts[("option_pricing", ("heston", "v0"))]
    assert not is_percent(variance.path, variance.spec)  # a variance is not a volatility
    decay = facts[("risk_report", ("filtered", "decay"))]
    assert not is_percent(decay.path, decay.spec)
    strikes = facts[("study_protection", ("grid", "put_strikes"))]
    assert strikes.spec.item is not None
    assert is_percent(strikes.path, strikes.spec.item)
    paths = facts[("future_lab", ("paths",))]
    assert not is_percent(paths.path, paths.spec)


def test_the_search_reads_names_keys_and_help_in_both_languages() -> None:
    facts = all_settings("backtest", _schema("backtest"))
    for text in ("ritardo segnale", "execution_lag", "DELAY signal"):
        assert find_settings(facts, text)[0].path == ("execution_lag",)
    assert find_settings(facts, "  ") == ()
    assert find_settings(facts, "no such thing") == ()
    future = all_settings("future_lab", _schema("future_lab"))
    assert ("plan", "horizon_years") in {f.path for f in find_settings(future, "orizzonte")}
    accents = find_settings(future, "volatilita")  # typed without its accent
    assert ("assumptions", "volatilities") in {f.path for f in accents}


def test_a_kind_without_a_layout_is_still_shown() -> None:
    text = Help(en="a", it="b")
    schema = KindSchema(inputs=(), parameters=(Field("new", FieldKind.TEXT, text),))
    assert [s.id for s in sections("brand_new", schema)] == ["method", "run"]
    assert all_settings("brand_new", schema)[0].name("en") == "new"
