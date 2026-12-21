"""The small pieces several screens share: headings, empty notes, names of analyses."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtWidgets import (
    QLabel,
)

from qrlab.experiments.examples import WorkspaceData
from qrlab_app.strings import tr

__all__ = ["PATH_ROLE", "age_text", "data_summary", "empty_note", "kind_text", "section"]

PATH_ROLE = 256  # Qt.ItemDataRole.UserRole


def section(text: str) -> QLabel:
    """Return a section heading (the theme's ``section`` role)."""
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


def empty_note(text: str) -> QLabel:
    """Return what an empty list says to do next; hidden until the list is empty (R5)."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "caption")
    label.setVisible(False)
    return label


def kind_text(kind: str | None, screens: Mapping[str, str], language: str) -> str:
    """Return an analysis by the name of its page (*The past*), as the side bar writes it."""
    if kind is None:
        return ""
    return tr(screens[kind], language) if kind in screens else kind


def age_text(days: int, language: str) -> str:
    """Say how long ago a file was updated: *today*, *yesterday*, *3 days ago*."""
    if days <= 0:
        return tr("data.age_today", language)
    if days == 1:
        return tr("data.age_yesterday", language)
    return tr("data.age_days", language, days=days)


def data_summary(state: WorkspaceData, language: str) -> str:
    """Say how many building-block datasets the workspace holds and how old (Home and Data).

    A broken link to the data comes first: it is not an empty store (22.12, B9).
    """
    if state.broken_link:
        return tr("home.data_broken", language, target=state.broken_link)
    if not state.stored:
        return tr("home.data_none", language)
    ages = [age for _, age in state.stored]
    return tr("home.data_state", language, count=len(state.stored), newest=min(ages),
              oldest=max(ages))  # fmt: skip
