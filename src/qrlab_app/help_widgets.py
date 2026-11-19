"""The help window: a screen's help, and its methodology pages in the same place (14.6b, R11)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QDialog, QPushButton, QTextBrowser, QVBoxLayout

from qrlab_app.help import page_markdown
from qrlab_app.strings import tr

__all__ = ["HelpView"]


class HelpView(QDialog):
    """Show a screen's help; a link to a methodology page opens it here, *Back* returns."""

    def __init__(self, markdown: str, folder: Path | None, title: str, language: str) -> None:
        """Show ``markdown``; ``folder`` holds the methodology pages (None: none shipped)."""
        super().__init__()
        self.setWindowTitle(title)
        self.resize(760, 640)
        self._intro = markdown
        self._folder = folder
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self.open_link)
        self.back_button = QPushButton(tr("help.back", language))
        self.back_button.clicked.connect(self.show_intro)
        layout = QVBoxLayout(self)
        layout.addWidget(self.back_button)
        layout.addWidget(self.browser, 1)
        self.show_intro()

    def show_intro(self) -> None:
        """Show the screen's help."""
        self.browser.setMarkdown(self._intro)
        self.back_button.setVisible(False)

    def open_link(self, url: QUrl) -> None:
        """Open a methodology page (``page:<name>``); any other link is ignored."""
        if url.scheme() != "page" or self._folder is None:
            return
        text = page_markdown(self._folder, url.path())
        if text is None:
            return
        self.browser.setMarkdown(text)
        self.back_button.setVisible(True)
