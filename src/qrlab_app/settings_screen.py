"""The settings: a list of groups, and one short page for each (design note 22.18, E)."""

from __future__ import annotations

import math
import platform
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QSize, Qt, qVersion
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab_app import preferences
from qrlab_app.app_settings import PreferencesPanel, SettingsCard, caption
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.controls import PageArea, Switch
from qrlab_app.display import cell_text
from qrlab_app.screen_parts import PATH_ROLE, section
from qrlab_app.strings import LANGUAGES, tr
from qrlab_app.theme import current_palette, icon
from qrlab_app.viewmodels import (
    SettingsViewModel,
    WorkspaceViewModel,
)

__all__ = ["GROUPS", "SettingsScreen", "app_version"]

GROUPS: dict[str, str] = {
    "general": "settings",
    "look": "adjustments",
    "numbers": "chart-line",
    "analyses": "microscope",
    "folders": "folder",
    "about": "info-circle",
}
"""The groups of the settings, in order, and their icons."""
_CARD_WIDTH = 820  # pixels: a line of settings stays readable on a wide screen


def _sample_chart(language: str) -> ChartModel | None:
    """Return a small invented chart, to show the colours and the height chosen."""
    months = pd.date_range("2020-01-31", periods=48, freq="ME").strftime("%Y-%m-%d")
    lines = {
        tr("settings.sample_line", language, number=n + 1): [
            100.0 + (0.9 - 0.25 * n) * m + 4.0 * math.sin(m / (3.0 + n)) for m in range(48)
        ]
        for n in range(3)
    }
    return ChartModel.from_frame(pd.DataFrame(lines, index=months))


def app_version() -> str:
    """Return the installed package version, or ``unknown`` when it is not installed."""
    try:
        return version("quant-research-lab")
    except PackageNotFoundError:  # pragma: no cover - the tests run on an installed package
        return "unknown"


class SettingsScreen(QWidget):
    """The settings by group, the working folders and information about the app."""

    def __init__(
        self,
        settings: SettingsViewModel,
        workspace: WorkspaceViewModel,
        language: str,
        *,
        settings_file: str,
        on_language: Callable[[str], bool],
        on_recent_change: Callable[[], None],
        open_other: Callable[[], None],
        on_look: Callable[[], None] = lambda: None,
        on_runs: Callable[[int], None] = lambda _count: None,
        on_ready: Callable[[bool], None] = lambda _on: None,
        pick_folder: Callable[[str], Path | None] = lambda _title: None,
        on_advanced: Callable[[bool], None] = lambda _on: None,
        confirm: Callable[[str], bool] = lambda _question: False,
    ) -> None:
        """Build the screen.

        ``on_language`` applies a choice and returns ``False`` when it was refused;
        ``open_other`` asks for another working folder; ``on_look`` draws the window again
        with a new appearance, ``on_runs`` lets more runs go at once (design note 22.10d),
        ``on_ready`` keeps a process ready for the next run or not (22.22) and
        ``on_advanced`` shows every page or the easy version. ``confirm`` asks before the
        settings go back to their first values.
        """
        super().__init__()
        self.settings = settings
        self.workspace = workspace
        self.language = language
        self.on_language = on_language
        self.on_recent_change = on_recent_change
        self.on_look = on_look
        self.on_runs = on_runs
        self.on_ready = on_ready
        self.on_advanced = on_advanced
        self._settings_file = settings_file
        self._open_other = open_other
        self.confirm = confirm
        self.preferences = PreferencesPanel(
            settings,
            language,
            on_look=on_look,
            on_runs=on_runs,
            on_ready=on_ready,
            pick_folder=pick_folder,
        )
        self.groups = QListWidget()
        self.groups.setObjectName("navigation")
        self.groups.setAccessibleName(tr("settings.groups", language))
        self.groups.setIconSize(QSize(18, 18))
        self.groups.setFixedWidth(20 * preferences.current().text_points)
        self.groups.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages = QStackedWidget()
        self.sample: QWidget | None = None  # drawn when its page is first shown: it is slow
        colour = current_palette(QApplication.instance()).text_secondary  # type: ignore[arg-type]
        for group, picture in GROUPS.items():
            self.groups.addItem(
                QListWidgetItem(icon(picture, colour), tr(f"settings.group.{group}", language))
            )
            content = QWidget()
            layout = QVBoxLayout(content)
            layout.setContentsMargins(4, 0, 12, 8)
            layout.setSpacing(10)
            for part in getattr(self, f"_{group}")():
                part.setMaximumWidth(_CARD_WIDTH)
                layout.addWidget(part)
            layout.addStretch(1)
            area = PageArea(content)
            area.setFrameShape(QFrame.Shape.NoFrame)
            self.pages.addWidget(area)
        self.groups.currentRowChanged.connect(self._group_chosen)
        layout_all = QHBoxLayout(self)
        layout_all.setContentsMargins(0, 0, 0, 0)
        layout_all.setSpacing(12)
        layout_all.addWidget(self.groups)
        layout_all.addWidget(self.pages, 1)
        self.groups.setCurrentRow(0)
        self.refresh()

    # ------------------------------------------------------------------ the groups
    def _general(self) -> list[QWidget]:
        lang = self.language
        self.advanced = Switch("", on=self.settings.version == "advanced")
        self.advanced.toggled.connect(self.on_advanced)
        self.languages = QComboBox()
        for code in LANGUAGES:
            self.languages.addItem(tr(f"language.{code}", lang), code)
        self.languages.setCurrentIndex(LANGUAGES.index(lang))
        self.languages.setMinimumWidth(200)
        self.languages.currentIndexChanged.connect(self._language_chosen)
        self.reset_button = QPushButton(tr("settings.reset", lang))
        self.reset_button.clicked.connect(self._reset)
        card = SettingsCard()
        for name, control in (
            ("advanced", self.advanced),
            ("language", self.languages),
            ("initial", self.reset_button),
        ):
            card.add(tr(f"settings.{name}", lang), tr(f"settings.{name}_note", lang), control)
        return [card]

    def _look(self) -> list[QWidget]:
        return [
            self.preferences.cards["look"],
            caption(tr("settings.look_note", self.language)),
        ]

    def _numbers(self) -> list[QWidget]:
        lang = self.language
        example = f"{cell_text(1234.56789, lang)}   {cell_text(0.0123456789, lang)}"
        self.sample_number = QLabel(example)
        self.sample_number.setProperty("role", "lead")
        self.sample_card = QFrame()
        self.sample_card.setProperty("role", "card")
        inner = QVBoxLayout(self.sample_card)
        inner.setContentsMargins(18, 14, 18, 14)
        inner.addWidget(caption(tr("settings.sample", lang)))
        inner.addWidget(self.sample_number)
        return [
            self.preferences.cards["numbers"],
            self.sample_card,
            caption(tr("settings.look_note", lang)),
        ]

    def _analyses(self) -> list[QWidget]:
        lang = self.language
        return [
            self.preferences.cards["analyses"],
            section(tr("settings.starting", lang)),
            caption(tr("settings.starting_note", lang)),
            self.preferences.cards["starting"],
        ]

    def _folders(self) -> list[QWidget]:
        lang = self.language
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_button = QPushButton(tr("settings.open_other", lang))
        self.open_button.clicked.connect(self._open_other)
        card = SettingsCard()
        card.add(tr("settings.folder", lang), tr("folder.tip", lang), self.open_button)
        card.span(self.folder)
        self.recent = QListWidget()
        self.recent.setMaximumHeight(160)
        self.recent.setAccessibleName(tr("settings.recent", lang))
        self.remove_button = QPushButton(tr("settings.remove", lang))
        self.clear_button = QPushButton(tr("settings.clear", lang))
        self.remove_button.clicked.connect(self._remove)
        self.clear_button.clicked.connect(self._clear)
        buttons = QWidget()
        line = QHBoxLayout(buttons)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.remove_button)
        line.addWidget(self.clear_button)
        line.addStretch(1)
        return [
            card,
            self.preferences.cards["folders"],
            section(tr("settings.recent", lang)),
            caption(tr("settings.recent_note", lang)),
            self.recent,
            buttons,
        ]

    def _about(self) -> list[QWidget]:
        lang = self.language
        self.about = QLabel(
            tr(
                "settings.version",
                lang,
                version=app_version(),
                python=platform.python_version(),
                qt=qVersion(),
            )
        )
        self.file_label = QLabel(tr("settings.file", lang, path=self._settings_file))
        self.file_label.setWordWrap(True)
        disclaimer = QLabel(tr("app.disclaimer", lang))
        disclaimer.setWordWrap(True)
        card = SettingsCard()
        for part in (self.about, disclaimer, self.file_label):
            card.span(part)
        return [card]

    def _group_chosen(self, row: int) -> None:
        if row < 0:
            return
        self.pages.setCurrentIndex(row)
        if list(GROUPS)[row] == "numbers" and self.sample is None:
            model = _sample_chart(self.language)
            assert model is not None  # forty-eight dated rows
            self.sample = view = ChartView(model, self.language)
            for part in (view.choices_label, view.choices):
                part.hide()  # a sample: its lines need no list to choose from
            layout = self.sample_card.layout()
            assert layout is not None
            layout.addWidget(self.sample)

    def show_group(self, row: int) -> None:
        """Show a group again, after the window was drawn anew."""
        self.groups.setCurrentRow(row)

    def _reset(self) -> None:
        """Put the settings back to their first values, once the user agrees."""
        if not self.confirm(tr("settings.reset_ask", self.language)):
            return
        self.settings.reset()
        self.advanced.setChecked(True)
        chosen = self.settings.preferences()
        self.on_runs(chosen.parallel_runs)
        self.on_ready(chosen.ready_runs == "on")
        self.on_look()

    def refresh(self) -> None:
        """Show the working folder, and list the recent workspaces."""
        current = self.workspace.root
        self.folder.setText(tr("home.none", self.language) if current is None else str(current))
        self.recent.clear()
        for entry in self.settings.recent():
            text = str(entry.path)
            item = QListWidgetItem(
                text if entry.exists else tr("home.missing", self.language, path=text)
            )
            item.setData(PATH_ROLE, text)
            self.recent.addItem(item)

    def _language_chosen(self, index: int) -> None:
        code = str(self.languages.itemData(index))
        if code != self.language and not self.on_language(code):
            self.languages.blockSignals(True)
            self.languages.setCurrentIndex(LANGUAGES.index(self.language))
            self.languages.blockSignals(False)

    def _remove(self) -> None:
        item = self.recent.currentItem()
        if item is not None:
            self.settings.forget(Path(str(item.data(PATH_ROLE))))
            self.refresh()
            self.on_recent_change()

    def _clear(self) -> None:
        self.settings.clear_recent()
        self.refresh()
        self.on_recent_change()
