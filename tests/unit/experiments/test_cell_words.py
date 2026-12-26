"""The words of the text cells (design note 22.17): worked by hand, then every table of words."""

from __future__ import annotations

import re

import pytest

from qrlab.blocks import CATALOGUE
from qrlab.experiments.answers import SentenceWriter
from qrlab.experiments.labels import (
    Unit,
    cell_words,
    column_label,
    is_known_cell,
    italian_date,
    shown_value,
    table_title,
)
from qrlab.experiments.labels._cell_words import CODES, ENGLISH, NAMED, PHRASES, SHARED

_MARKER = re.compile(r"\{(n|d|name|w|any)\}")


def _said(text: str, column: str = "", kind: str = "", table: str = "") -> tuple[str, str]:
    return tuple(cell_words(kind, table, column, text, x) for x in ("it", "en"))  # type: ignore[return-value]


# ------------------------------------------------------------------ section E of the design note
@pytest.mark.parametrize(
    ("kind", "table", "column", "recorded", "italian", "english"),
    [
        ("risk_report", "var_es", "method", "filtered_historical",
         "Simulazione storica filtrata", "Filtered historical simulation"),
        ("history_lab", "drawdowns", "recovery", "not recovered",
         "non recuperata", "not recovered"),
        ("option_pricing", "checks", "note", "hedged at 18.5161 %, every 21 days",
         "coperta al 18,5161 %, ogni 21 giorni", "hedged at 18.5161 %, every 21 days"),
        ("option_pricing", "checks", "note", "hedged at 20 %, every 1 day",
         "coperta al 20 %, ogni giorno", "hedged at 20 %, every 1 day"),
        ("model_check", "coverage", "note", "not enough data: 48 periods, 60 needed",
         "dati insufficienti: 48 periodi, ne servono 60",
         "not enough data: 48 periods, 60 needed"),
        ("construction_lab", "portfolios", "binding", "euro_cash at its max 30%",
         "Liquidità in euro al suo massimo del 30 %", "Euro cash at its max 30%"),
        ("fama_macbeth", "assets", "asset", "equity_world / bonds",
         "Equity world / Bonds", "Equity world / Bonds"),
        ("explain_lab", "warnings", "warning", "market and euro_gov_10y move almost together "
         "(correlation 0.93): their two sensitivities are hard to tell apart",
         "«Mercato azionario» e «Titoli di Stato in euro, 10 anni» si muovono quasi insieme "
         "(correlazione 0,93): le loro due sensibilità sono difficili da distinguere",
         "Share market and Euro government bonds, 10 years move almost together (correlation "
         "0.93): their two sensitivities are hard to tell apart"),
        ("explain_lab", "warnings", "warning", "the factor files run from 1990-07 to 2025-10: the "
         "portfolios' other months are left out",
         "i file dei fattori vanno da 1990-07 a 2025-10: gli altri mesi dei portafogli restano "
         "fuori",
         "the factor files run from 1990-07 to 2025-10: the portfolios' other months are left "
         "out"),
        ("explain_lab", "exposures", "factor", "value", "Valore", "Value"),
        ("explain_lab", "attribution", "segment", "my own group", "my own group", "my own group"),
        ("explain_lab", "summary", "portfolio", "reference", "Riferimento", "Reference"),
        ("explain_portfolio", "warnings", "holding", "today", "I fondi di oggi", "Today's funds"),
        ("explain_portfolio", "attribution", "part", "moves",
         "Cosa hai comprato e venduto nel mese", "What you bought and sold in the month"),
        ("explain_portfolio", "questions", "left_out", "months of prices shared by today's funds "
         "and the factors: 9, at least 36 are needed; the shortest history is My Fund's, from "
         "2021-04",
         "mesi di prezzi in comune fra i fondi di oggi e i fattori: 9, ne servono almeno 36; la "
         "storia più corta è quella di My Fund, da 2021-04",
         "months of prices shared by today's funds and the factors: 9, at least 36 are needed; "
         "the shortest history is My Fund's, from 2021-04"),
        ("explain_portfolio", "warnings", "warning", "the reference's blocks have no return in "
         "2021-11, 2021-12: left out",
         "i mattoni del riferimento non hanno rendimenti in 2021-11, 2021-12: mesi rimasti fuori",
         "the reference's blocks have no return in 2021-11, 2021-12: left out"),
        ("shock_lab", "coverage", "note", "a sentence nobody knows",
         "a sentence nobody knows", "a sentence nobody knows"),
    ],
)  # fmt: skip
def test_the_worked_examples(
    kind: str, table: str, column: str, recorded: str, italian: str, english: str
) -> None:
    assert _said(recorded, column, kind, table) == (italian, english)


# ------------------------------------------------------------------------------ how it reads
def test_a_code_means_what_its_column_says() -> None:
    assert _said("normal", "method", "risk_report")[0] == "Normale"
    assert _said("credit", "asset_class")[0] == "Obbligazioni societarie"
    # A portfolio called ``normal`` is a name: it is never translated.
    assert _said("normal", "candidate", "future_lab") == ("Normal", "Normal")
    assert _said("continuous", "strategy", "backtest_lab") == ("Continuous", "Continuous")
    # ... but a block and an episode of the library have names of their own.
    assert _said("gold_implied", "asset")[0] == CATALOGUE["gold_implied"].name_it
    assert _said("gfc_2007", "shock", "shock_lab")[0] == "Crisi finanziaria, 2007"


def test_a_list_is_said_only_when_every_part_is_known() -> None:
    both = "not recovered; hedged at 20 %, every 1 day"
    assert _said(both, "recovery", "history_lab")[0] == (
        "non recuperata; coperta al 20 %, ogni giorno"
    )
    half = "not recovered; something new"
    assert _said(half, "recovery", "history_lab") == (half, half)
    assert not is_known_cell("history_lab", "drawdowns", "recovery", half)


def test_dates_have_italian_months_and_digits_stay() -> None:
    assert italian_date("3 Sep 1929") == "3 set 1929"
    assert italian_date("2015-01") == "2015-01"
    assert italian_date("Marching May") == "Marching mag"  # whole words only
    assert italian_date("4 September 1939") == "4 settembre 1939"


def test_numbers_keep_their_digits() -> None:
    said = _said("hedged at 1,234.5 %, every 21 days")[0]
    assert said == "coperta al 1.234,5 %, ogni 21 giorni"


def test_a_value_is_shown_in_words_or_in_its_unit() -> None:
    where = ("risk_report", "var_es", "method")
    assert shown_value(*where, "garch", Unit.TEXT, "it") == "GARCH"
    assert shown_value(*where, "nobody knows", Unit.TEXT, "it") == "nobody knows"
    assert shown_value(*where, 0.125, Unit.PERCENT, "it") == "12,5 %"
    # A block's name comes from the catalogue, a setting's from the settings, as before.
    assert shown_value("", "", "block", "gold_implied", Unit.BLOCK, "it") == "Oro"


def test_the_italian_answer_has_the_words_and_the_english_one_the_record() -> None:
    italian, english = SentenceWriter("it"), SentenceWriter("en")
    assert italian.words("future_lab", "method", "bootstrap") == "«Mesi passati riestratti»"
    assert english.words("future_lab", "method", "bootstrap") == "bootstrap"
    assert italian.words("future_lab", "method", "my_method") == "my_method"
    assert italian.quotes[0] == ("bootstrap", Unit.TEXT)


# ------------------------------------------------------------------------------ the tables of words
def test_every_phrase_has_the_same_places_in_both_languages() -> None:
    for english, italian in PHRASES:
        places = _MARKER.findall(english)
        used = {int(n) for n in re.findall(r"\{(\d+)\}", italian)}
        assert used <= set(range(len(places))), (english, italian)
        # No number, date or name is lost; the library's English name of a block may be.
        assert {places[i] for i in set(range(len(places))) - used} <= {"any"}, (english, italian)
        assert not _MARKER.search(italian), italian


SAMPLES = {"n": ("5", "5"), "d": ("2020-01", "2020-01"), "name": ("foo", "Foo"),
           "w": ("none", "nessuno"), "any": ("Xx", "Xx")}  # fmt: skip


@pytest.mark.parametrize(("english", "italian"), PHRASES)
def test_every_phrase_is_reached(english: str, italian: str) -> None:
    """The first phrase that fits wins: a general one must not hide a precise one after it."""
    recorded = _MARKER.sub(lambda m: SAMPLES[m[1]][0], english)
    said = italian.format(*(SAMPLES[m][1] for m in _MARKER.findall(english)))
    assert cell_words("", "", "", recorded, "it") == said


def test_a_phrase_recorded_with_a_code_has_english_words() -> None:
    phrases = [english for english, _ in PHRASES]
    assert set(ENGLISH) <= set(phrases)
    for phrase in phrases:
        assert "_" not in ENGLISH.get(phrase, _MARKER.sub("", phrase)), phrase
    for phrase, words in ENGLISH.items():
        places = _MARKER.findall(phrase)
        used = {int(n) for n in re.findall(r"\{(\d+)\}", words)}
        assert used <= set(range(len(places))), phrase
        assert {places[i] for i in set(range(len(places))) - used} <= {"any"}, phrase


@pytest.mark.parametrize(
    ("where", "recorded", "italian", "english"),
    [
        (("history_lab", "study", "measure"), "equity_put_payoffs_a_year",
         "Equity put: incassi all'anno", "Equity put: payoffs a year"),
        (("option_pricing", "checks", "contract"), "value over the profiles' spots",
         "valore sui prezzi dei profili", "value over the profiles' spots"),
        (("option_pricing", "simulation", "series"), "call_100 (qe_m)",
         "Call 100 (QE, corretto)", "Call 100 (QE, corrected)"),
        (("projection", "sensitivity", "change"), "inflation +1 pp",
         "inflazione +1 punto", "inflation +1 pp"),
        (("options_lab", "checks", "contract"), "leg_1", "Opzione 1", "Leg 1"),
        (("portfolio_report", "mapping", "suggestion"), "none", "nessuno", "none"),
        (("study_volatility_managed", "scalars", "dsr_best_variant"), "RMW | cap inf | cost 0 bp",
         "RMW | senza tetto | costo 0 pb", "RMW | no cap | cost 0 bp"),
    ],
)  # fmt: skip
def test_what_the_reading_of_every_text_found(
    where: tuple[str, str, str], recorded: str, italian: str, english: str
) -> None:
    assert cell_words(*where, recorded, "it") == italian
    assert cell_words(*where, recorded, "en") == english


def test_no_forward_says_why_in_italian() -> None:
    recorded = (
        "no forward: parity failed: the discount factor that parity implies, -0.1, is not "
        "positive: the quotes do not follow C - P = D (F - K), and no rate and dividend_yield given"
    )
    assert cell_words("vol_surface", "quotes_out", "reason", recorded, "it") == (
        "nessun forward: la parità non riesce: il fattore di sconto che la parità implica, -0,1, "
        "non è positivo: le quotazioni non seguono C - P = D (F - K), e non sono indicati tasso e "
        "rendimento da dividendi"
    )


@pytest.mark.parametrize("unit", list(Unit))
def test_an_empty_cell_is_a_dash_in_every_column(unit: Unit) -> None:
    assert shown_value("backtest_lab", "sensitivity", "note", float("nan"), unit, "it") == "—"


def test_the_inflation_among_the_blocks_has_its_word() -> None:
    where = ("future_lab", "assumptions", "series")
    assert shown_value(*where, "inflation", Unit.BLOCK, "it") == "Inflazione"
    assert shown_value(*where, "gold_implied", Unit.BLOCK, "it") == "Oro"
    assert shown_value(*where, "my_fund", Unit.BLOCK, "it") == "my_fund"  # the owner's own key
    unmapped = ("portfolio_report", "block_weights", "block")
    assert shown_value(*unmapped, "(unmapped)", Unit.BLOCK, "it") == "(non mappato)"


def test_no_phrase_is_listed_twice() -> None:
    listed = [english for english, _ in PHRASES]
    assert len(set(listed)) == len(listed)


def test_every_code_has_words_in_both_languages() -> None:
    for words in (SHARED, NAMED, *CODES.values()):
        for code, (english, italian) in words.items():
            assert english.strip(), code
            assert italian.strip(), code
            assert "_" not in english + italian, code


@pytest.mark.parametrize("block", sorted(CATALOGUE))
def test_how_every_block_is_built_is_said(block: str) -> None:
    assert is_known_cell("asset_history", "coverage", "method", CATALOGUE[block].method)


# ------------------------------------------------------------------------------ headers
def test_the_regimes_and_the_account_have_headers() -> None:
    def words(kind: str, table: str, column: str) -> str:
        label = column_label(kind, table, column)
        assert label is not None
        return label.it

    where = ("risk_report", "regime_probabilities")
    assert words(*where, "smoothed regime 2") == "Regime 2, con tutti i dati"
    assert words(*where, "filtered regime 1") == "Regime 1, con i dati fino a quel giorno"
    assert words("future_lab", "correlation", "inflation") == "Inflazione"
    assert words("portfolio_report", "risk_contributions", "share") == "Quota della volatilità"
    assert words("backtest_lab", "summary", "borrow_fees_paid") == "Commissioni di prestito pagate"
    # The tax tables have the report's own words.
    assert table_title("portfolio_report", "tax_events", "it") == "Vendite e imposte"
    assert words("portfolio_report", "wealth_tax_years", "stamp_duty") == "Imposta di bollo"
