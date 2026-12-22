"""Help on every screen (design note 14.6b, step R11)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication

from app_helpers import nerd
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import kind_notes
from qrlab_app.help import (
    HELP_PAGES,
    help_markdown,
    methodology_folder,
    page_markdown,
    plain_markdown,
)
from qrlab_app.help_widgets import HelpView
from qrlab_app.main_window import NAVIGATION, MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.strings import STRINGS
from qrlab_app.viewmodels import SettingsViewModel
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
PAGES = ROOT / "docs" / "methodology"


def test_sphinx_roles_become_plain_code() -> None:
    assert (
        plain_markdown("See {py:func}`qrlab.metrics.cagr` here.")
        == "See `qrlab.metrics.cagr` here."
    )
    assert plain_markdown("{doc}`../ARCHITECTURE` and {py:class}`X`") == "`../ARCHITECTURE` and `X`"
    assert plain_markdown("`code` and $W^{P/n}$ stay") == "`code` and $W^{P/n}$ stay"


def test_every_screen_has_its_help_and_every_page_exists() -> None:
    keys = {key for _, group in NAVIGATION for key in group}
    assert set(HELP_PAGES) == keys
    for key in keys:
        assert f"help.{key}" in STRINGS["en"]
        assert f"help.{key}" in STRINGS["it"]
    for pages in HELP_PAGES.values():
        for page in pages:
            text = page_markdown(PAGES, page)
            assert text is not None, page
            assert "{py:" not in text
    assert page_markdown(PAGES, "nowhere") is None


def test_the_help_of_a_screen() -> None:
    found = help_markdown("nav.future", ("future_lab",), "it", PAGES)
    lines = found.splitlines()
    assert lines[:5] == [
        "## Il futuro",
        "",
        f"*{STRINGS['it']['nav.future.question']}*",
        "",
        STRINGS["it"]["help.nav.future"],
    ]
    assert "### Cosa tenere a mente" in lines
    for note in kind_notes("future_lab", "it"):
        assert lines.count(f"- {note}") == 1
    assert "### Per approfondire (in inglese)" in lines
    assert lines[-2:] == [
        "- [Projection overconfidence](page:projections)",
        "- [Overfitting and multiple testing](page:overfitting)",
    ]


def test_notes_shared_by_kinds_are_said_once() -> None:
    found = help_markdown("nav.risk", ("risk_report", "scenario_analysis"), "en", PAGES)
    advice = kind_notes("risk_report", "en")[-1]  # the not-advice line every kind ends with
    assert found.splitlines().count(f"- {advice}") == 1


def test_help_without_notes_pages_or_folder(tmp_path: Path) -> None:
    home = help_markdown("nav.home", (), "en", PAGES)
    assert "###" not in home  # no analyses, no pages
    shipped_without = help_markdown("nav.future", ("future_lab",), "en", None)
    assert shipped_without.endswith("The method pages are not in this installation.\n")
    (tmp_path / "projections.md").write_text("# Projections\n", encoding="utf-8")
    partial = help_markdown("nav.future", ("future_lab",), "en", tmp_path)
    assert partial.endswith("- [Projections](page:projections)\n")  # a missing page is skipped


def test_where_the_pages_are(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert methodology_folder() == PAGES
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert methodology_folder() is None
    (tmp_path / "methodology").mkdir()
    assert methodology_folder() == tmp_path / "methodology"


def test_the_spec_ships_the_pages() -> None:
    spec = (ROOT / "packaging" / "qrlab.spec").read_text(encoding="utf-8")
    assert '"methodology"' in spec


# ------------------------------------------------------------------------------ the window
def test_a_link_opens_its_page_and_back_returns(qapp: QApplication) -> None:
    view = HelpView("## Intro\n\n- [Projections](page:projections)\n", PAGES, "Help", "en")
    assert view.windowTitle() == "Help"
    assert view.back_button.isHidden()
    assert "Intro" in view.browser.toPlainText()
    view.open_link(QUrl("https://example.org"))  # not a page: ignored
    view.open_link(QUrl("page:nowhere"))  # not shipped: ignored
    assert "Intro" in view.browser.toPlainText()
    view.open_link(QUrl("page:projections"))
    assert view.browser.toPlainText().startswith("Projection overconfidence")
    assert not view.back_button.isHidden()
    view.back_button.click()
    assert "Intro" in view.browser.toPlainText()
    without = HelpView("## Intro\n", None, "Help", "en")
    without.open_link(QUrl("page:projections"))  # no pages shipped
    assert "Intro" in without.browser.toPlainText()


class Memory:
    """Settings kept in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class Held:
    """Runs that never end."""

    def __call__(self, config: Path) -> Held:
        return self

    def poll(self) -> Outcome | None:
        return None

    def cancel(self) -> None:
        return None


def test_help_from_every_screen(qapp: QApplication) -> None:
    def choice(prompt: str, options: Sequence[str]) -> str | None:
        return None

    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: None, ask_choice=choice,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    window = MainWindow(kinds=KINDS, dialogs=dialogs, settings=nerd(SettingsViewModel(
        Memory(), system_language="en_GB")), now=lambda: datetime(2026, 11, 19, tzinfo=UTC),
        starter=Held())  # fmt: skip
    assert window.help_button.accessibleName() == "Help (F1)"
    window.help_button.click()
    assert window.help_view is not None
    assert window.help_view.windowTitle() == "Help: Home"
    window.go_to(window.screen_for("future_lab"))
    window.help_shortcut.activated.emit()  # F1
    assert window.help_view.windowTitle() == "Help: The future"
    assert "What to keep in mind" in window.help_view.browser.toPlainText()
    window.close()
