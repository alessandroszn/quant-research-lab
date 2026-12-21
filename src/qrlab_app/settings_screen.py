"""Language, appearance, recent workspaces and information about the app."""

from __future__ import annotations

import platform
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from PySide6.QtCore import Qt, qVersion
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from qrlab_app.app_settings import PreferencesPanel
from qrlab_app.screen_parts import PATH_ROLE, section
from qrlab_app.strings import LANGUAGES, tr
from qrlab_app.viewmodels import (
    SettingsViewModel,
    WorkspaceViewModel,
)

__all__ = ["SettingsScreen", "app_version"]


def app_version() -> str:
    """Return the installed package version, or ``unknown`` when it is not installed."""
    try:
        return version("quant-research-lab")
    except PackageNotFoundError:  # pragma: no cover - the tests run on an installed package
        return "unknown"


class SettingsScreen(QWidget):
    """Language, recent workspaces and information about the app."""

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
        pick_folder: Callable[[str], Path | None] = lambda _title: None,
    ) -> None:
        """Build the screen.

        ``on_language`` applies a choice and returns ``False`` when it was refused;
        ``open_other`` asks for another working folder; ``on_look`` draws the window again
        with a new appearance and ``on_runs`` lets more runs go at once (design note 22.10d).
        """
        super().__init__()
        self.settings = settings
        self.workspace = workspace
        self.language = language
        self.on_language = on_language
        self.on_recent_change = on_recent_change
        self.languages = QComboBox()
        for code in LANGUAGES:
            self.languages.addItem(tr(f"language.{code}", language), code)
        self.languages.setCurrentIndex(LANGUAGES.index(language))
        self.languages.currentIndexChanged.connect(self._language_chosen)
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.open_button = QPushButton(tr("settings.open_other", language))
        self.open_button.clicked.connect(open_other)
        self.recent = QListWidget()
        self.recent.setMaximumHeight(160)
        self.remove_button = QPushButton(tr("settings.remove", language))
        self.clear_button = QPushButton(tr("settings.clear", language))
        self.remove_button.clicked.connect(self._remove)
        self.clear_button.clicked.connect(self._clear)
        self.about = QLabel(
            tr(
                "settings.version",
                language,
                version=app_version(),
                python=platform.python_version(),
                qt=qVersion(),
            )
        )
        self.file_label = QLabel(tr("settings.file", language, path=settings_file))
        self.file_label.setWordWrap(True)
        disclaimer = QLabel(tr("app.disclaimer", language))
        disclaimer.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.clear_button)
        content = QWidget()
        area = QScrollArea()  # a small window scrolls: it is never forced to grow
        area.setWidgetResizable(True)
        area.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        layout = QVBoxLayout(content)
        layout.setSpacing(8)
        layout.addWidget(section(tr("settings.language", language)))
        layout.addWidget(self.languages, alignment=Qt.AlignmentFlag.AlignLeft)
        self.preferences = PreferencesPanel(
            settings, language, on_look=on_look, on_runs=on_runs, pick_folder=pick_folder
        )
        layout.addWidget(self.preferences)
        layout.addWidget(section(tr("settings.folder", language)))
        layout.addWidget(self.folder)
        layout.addWidget(self.open_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(section(tr("settings.recent", language)))
        layout.addWidget(self.recent)
        layout.addLayout(buttons)
        layout.addWidget(section(tr("settings.about", language)))
        layout.addWidget(self.about)
        layout.addWidget(disclaimer)
        layout.addWidget(self.file_label)
        layout.addStretch()
        self.refresh()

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
