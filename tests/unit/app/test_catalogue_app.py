"""The page "What can I do" and the six groups of the settings (design note 22.18, C and E)."""

from __future__ import annotations

import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app_helpers import FakeUser, MemoryStore, make_settings, make_window
from qrlab.experiments.catalogue import catalogue
from qrlab.experiments.workspace import create_workspace
from qrlab_app import examples
from qrlab_app.catalogue import STUDIES, CatalogueViewModel, file_name
from qrlab_app.catalogue_texts import CARDS, card
from qrlab_app.main_window import ANALYSIS_SCREENS, MainWindow
from qrlab_app.settings_screen import GROUPS

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 12, 26, tzinfo=UTC)
ITEMS = {item.id: item for item in catalogue(ROOT)}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return create_workspace(tmp_path / "ws")


def _window(folder: Path | None, user: FakeUser | None = None) -> MainWindow:
    window = make_window(user or FakeUser(folder))
    if folder is not None:
        assert window.home.open_folder(folder)
    window.go_to_key("nav.catalogue")
    return window


def _page(window: MainWindow) -> str:
    return window.page_keys[window.stack.currentIndex()]


def _shown(window: MainWindow) -> list[str]:
    page = window.catalogue
    return [name for name, one in page.cards.items() if one.isVisibleTo(page)]


# ------------------------------------------------------------------------------ the words
def test_every_analysis_has_its_words_in_both_languages() -> None:
    assert set(CARDS) == set(ITEMS)
    for language in ("en", "it"):
        questions = [card(name, language).question for name in ITEMS]
        assert len(set(questions)) == len(questions)  # two cards are never confused
        assert all("?" in q for q in questions)
        assert all(card(name, language).line.endswith((".", "…")) for name in ITEMS)
        names = [file_name(q) for q in questions]
        assert len(set(names)) == len(names)
        assert all(re.fullmatch(r"[a-z0-9_]{1,60}", name) for name in names)


def test_file_names() -> None:
    assert file_name("Quant'è alto il rischio?") == "quant_e_alto_il_rischio"
    assert file_name("Is 60% in shares enough?") == "is_60_in_shares_enough"
    # By hand: "how_" and thirteen "long" with their dashes are 3 + 13 * 5 = 68 letters; the last
    # word that ends within 60 is the eleventh, at 3 + 11 * 5 = 58.
    assert file_name("How " + "long " * 13) == "how" + "_long" * 11


# ------------------------------------------------------------------------------ the page
def test_readable_without_a_folder(qapp: QApplication) -> None:
    window = _window(None)
    page = window.catalogue
    assert len(_shown(window)) == 84
    assert page.count.text() == "84 of 84"
    one = page.cards["shock_lab"]
    assert one.badge.text() == ""  # nothing is known about a folder that is not open
    assert one.button.text() == "Try"
    one.button.click()  # asks for a folder; none is chosen
    assert _page(window) == "nav.catalogue"
    assert window.queue.entries == []
    window.close()


def test_the_search_and_the_filters(qapp: QApplication, folder: Path) -> None:
    window = _window(folder)
    page = window.catalogue
    page.status.setCurrentIndex(page.status.findData("own"))
    assert len(_shown(window)) == 7
    page.status.setCurrentIndex(page.status.findData("ready"))
    assert len(_shown(window)) == 27  # the examples that read no file, counted by hand
    page.status.setCurrentIndex(0)
    page.pages.setCurrentIndex(page.pages.findData("nav.options"))
    assert set(_shown(window)) == {
        n for n, i in ITEMS.items()
        if i.kind in ("option_pricing", "options_lab", "vol_surface", "hedging_lab")
    }  # fmt: skip
    assert page.empty_button.isVisibleTo(page)
    page.words.setText("no such thing at all")
    assert _shown(window) == []
    assert page.nothing.isVisibleTo(page)
    page.words.clear()
    page.pages.setCurrentIndex(page.pages.findData(STUDIES))
    assert len(_shown(window)) == 21
    assert not page.empty_button.isVisibleTo(page)  # a study does not start from an empty sheet
    window.close()


def test_accents_and_capitals_do_not_matter(qapp: QApplication, folder: Path) -> None:
    window = _window(folder)
    model = window.catalogue.model
    question = next(card(n, "it").question for n in ITEMS if "à" in card(n, "it").question)
    (entry,) = [e for e in model.entries if card(e.item.id, "it").question == question]
    plain = question.replace("à", "a").replace("è", "e").replace("ì", "i").upper()
    plain = plain.replace("Ù", "U").replace("Ò", "O")
    assert model.fits(entry, "it", words=plain, group="", status="")
    window.close()


# ------------------------------------------------------------------------------ trying
def test_try_copies_and_runs_and_never_overwrites(qapp: QApplication, folder: Path) -> None:
    window = _window(folder)
    window.catalogue.cards["shock_lab"].button.click()
    assert _page(window) == "nav.shocks"
    name = file_name(card("shock_lab", "en").question)
    path = folder / "configs" / f"{name}.toml"
    written = path.read_bytes()
    assert tomllib.loads(written.decode())["experiment"]["name"] == name
    assert [e.config for e in window.queue.entries] == [path]
    window.tick()
    screen = window.screen_for("shock_lab")
    assert (folder / "results" / name / "record.json").is_file()
    assert screen.model.status == "done"
    assert not screen.invented_note.isVisibleTo(screen)

    # The same again: nothing new is written or run, its result is shown.
    window.go_to_key("nav.catalogue")
    window.catalogue.cards["shock_lab"].button.click()
    assert _page(window) == "nav.shocks"
    assert len(window.queue.entries) == 1
    assert sorted(p.name for p in (folder / "configs").glob("*.toml")) == [f"{name}.toml"]

    # The user changed that file: it stays as it is, and the new copy gets a number.
    path.write_bytes(written + b"\n[notes]\n")
    window.catalogue.cards["shock_lab"].button.click()
    assert path.read_bytes() == written + b"\n[notes]\n"
    assert (folder / "configs" / f"{name}_2.toml").is_file()
    window.tick()
    window.close()


def test_made_up_data_are_said_over_the_results(qapp: QApplication, folder: Path) -> None:
    window = _window(folder)
    one = window.catalogue.cards["backtest"]
    assert (one.badge.text(), one.button.text()) == ("Invented data", "Try")
    one.button.click()
    window.tick()
    screen = window.screen_for("backtest")
    assert screen.model.status == "done"
    assert screen.invented_note.isVisibleTo(screen)
    window.close()


def test_own_funds_and_missing_data_lead_to_their_pages(qapp: QApplication, folder: Path) -> None:
    window = _window(folder)
    window.catalogue.cards["portfolio_report"].button.click()
    assert _page(window) == "nav.portfolios"
    window.go_to_key("nav.catalogue")
    one = window.catalogue.cards["history_lab_jst"]
    assert one.note.text()
    one.button.click()
    assert _page(window) == "nav.data"
    data = window.data
    assert data.wanted_card.isVisibleTo(data)
    assert card("history_lab_jst", "en").question in data.wanted.text()
    assert not data.wanted_button.isVisibleTo(data)  # that database is downloaded by hand
    window.catalogue.cards["history_lab"].button.click()
    assert data.wanted_button.isVisibleTo(data)
    assert window.queue.entries == []
    assert list((folder / "configs").glob("*.toml")) == []
    window.close()


def test_a_study_changed_in_the_folder_is_refused_on_the_page(
    qapp: QApplication, folder: Path
) -> None:
    window = _window(folder)
    item = ITEMS["study5_future"]
    place = folder / "configs" / "studies" / item.path.name
    place.parent.mkdir()
    place.write_bytes(b"changed")
    window.try_analysis(item)
    assert "different study" in window.catalogue.message.text()
    assert place.read_bytes() == b"changed"
    assert window.queue.entries == []
    window.close()


def test_a_new_analysis_opens_the_catalogue_on_its_page(qapp: QApplication, folder: Path) -> None:
    user = FakeUser(folder)
    window = _window(folder, user)
    screen = window.screen_for("shock_lab")
    window.go_to(screen)
    screen.new_button.click()
    assert _page(window) == "nav.catalogue"
    assert window.catalogue.group == "nav.shocks"
    assert set(_shown(window)) == {n for n, i in ITEMS.items() if i.kind == "shock_lab"}
    user.texts = ["mine"]
    window.catalogue.empty_button.click()  # the last choice: from an empty sheet
    assert _page(window) == "nav.shocks"
    assert (folder / "configs" / "mine.toml").is_file()
    window.close()


def test_a_program_without_its_examples(
    qapp: QApplication, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(folder)
    model = CatalogueViewModel(
        window.workspace, examples_source=lambda: None, screens=ANALYSIS_SCREENS, now=lambda: NOW
    )
    assert model.refresh() == []
    monkeypatch.setattr(window.catalogue.model, "_items", ())
    window.catalogue.refresh()
    assert window.catalogue.message.text()
    user_texts: list[str] = []
    screen = window.screen_for("shock_lab")
    monkeypatch.setattr(screen, "new_from", lambda *, choices: user_texts.append(str(choices)))
    window.go_to(screen)
    screen.new_button.click()
    assert user_texts == ["True"]  # as before: the questions, with the empty sheet
    window.close()


def test_the_examples_of_an_installed_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression (22.18): an installed package had no examples, so the catalogue was empty.
    module = tmp_path / "site-packages" / "qrlab_app" / "examples.py"
    monkeypatch.setattr(examples, "__file__", str(module))
    assert examples.examples_source() is None
    shipped = module.parent / "shipped"
    (shipped / "configs" / "experiments").mkdir(parents=True)
    (shipped / "configs" / "experiments" / "example_a.toml").write_text("", "utf-8")
    (shipped / "examples" / "data" / "blocks").mkdir(parents=True)
    assert examples.examples_source() == shipped.resolve()
    # The package is built with every folder the catalogue and the example workspace read.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    sent = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert sent == {
        name: f"qrlab_app/shipped/{name}"
        for name in ("configs/experiments", "configs/studies", "configs/checks",
                     "configs/csv_mappings", "configs/scenarios", "examples/data", "examples/lab")
    }  # fmt: skip


# ------------------------------------------------------------------------------ settings
def test_the_settings_in_six_groups(qapp: QApplication) -> None:
    window = make_window(FakeUser(None))
    page = window.settings_screen
    assert list(GROUPS) == ["general", "look", "numbers", "analyses", "folders", "about"]
    assert page.groups.count() == page.pages.count() == 6
    drawn = [page.sample]
    page.show_group(2)
    drawn.append(page.sample)
    assert drawn[0] is None  # its chart is slow: drawn when first shown
    assert drawn[1] is not None
    assert page.pages.currentIndex() == 2
    page.show_group(0)
    page.show_group(2)
    assert page.sample is drawn[1]
    window.close()


def test_the_first_values_come_back_once_the_user_agrees(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = MemoryStore({"version": "easy", "start_currency": "USD",
                         "language": "en"})  # fmt: skip
    settings = make_settings(store)
    settings.remember(tmp_path)
    settings.set_preference("text_points", 13)
    user = FakeUser(None)
    window = make_window(user, settings)
    user.confirm_answer = False
    window.settings_screen.reset_button.click()
    assert settings.preferences().text_points == 13  # refused: nothing changes
    assert settings.starting_values() == {"currency": "USD"}
    user.confirm_answer = True
    window.settings_screen.reset_button.click()
    assert settings.preferences().text_points == 10
    assert settings.starting_values() == {}
    assert settings.version == "advanced"
    assert window.version == "advanced"
    assert [r.path for r in settings.recent()] == [tmp_path.resolve()]  # the folders stay
    window.close()
