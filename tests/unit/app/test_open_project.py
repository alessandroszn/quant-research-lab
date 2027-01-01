"""A project file given at start-up, as a double click gives it (design note 14.6c).

Every case is a folder tree made in a temporary folder; the window is never shown and the
dialogs answer from preset values.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from qrlab.experiments.kinds import KINDS
from qrlab_app.lab import LabViewModel
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 22, 12, tzinfo=UTC)
EXAMPLE = "example-portfolio-lab"


class Memory:
    """Settings kept in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class Held:
    """Runs that never end: the queue only holds them."""

    def __call__(self, config: Path) -> Held:
        return self

    def poll(self) -> Outcome | None:
        return None

    def cancel(self) -> None:
        return None


class User:
    """Answers the dialogs from preset values and records what it was asked."""

    def __init__(self) -> None:
        self.folder: Path | None = None
        self.texts: list[str | None] = []
        self.choice: str | None = None
        self.options: list[str] = []
        self.save_answer: str | None = "save"
        self.asked: list[str] = []

    def dialogs(self) -> Dialogs:
        def choice(prompt: str, options: Sequence[str]) -> str | None:
            self.asked.append(prompt)
            self.options = list(options)
            return self.choice

        def text(prompt: str) -> str | None:
            self.asked.append(prompt)
            return self.texts.pop(0)

        return Dialogs(
            pick_folder=lambda t: self.folder, ask_text=text, ask_choice=choice,
            confirm=lambda q: True, ask_save=lambda q: self.save_answer, inform=lambda m: None,
            open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
        )  # fmt: skip


def _window(user: User) -> MainWindow:
    settings = SettingsViewModel(Memory(), system_language="en_GB")
    return MainWindow(kinds=KINDS, dialogs=user.dialogs(), settings=settings,
                      now=lambda: NOW, starter=Held())  # fmt: skip


def _examples(parent: Path, name: str = "ws") -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(parent, name)


def _loose(folder: Path, name: str = "plan.qrlab", text: str | None = None) -> Path:
    """Write a project file outside any workspace (in Downloads, say)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    example = (ROOT / "examples" / "lab" / f"{EXAMPLE}.qrlab").read_text(encoding="utf-8")
    path.write_bytes((example if text is None else text).encode("utf-8"))
    return path


def _selected(window: MainWindow) -> str | None:
    """Read the selected project afresh (mypy keeps no narrowing across calls)."""
    return window.lab.model.selected


def _projects(window: MainWindow) -> list[str]:
    """Return the projects listed, by their own names."""
    listed = [window.lab.projects.item(i) for i in range(window.lab.projects.count())]
    return [str(item.data(Qt.ItemDataRole.UserRole)) for item in listed]


# ---------------------------------------------------------------------- inside a workspace
def test_a_project_in_a_workspace_opens_it_on_the_lab(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    user = User()
    window = _window(user)
    window.open_project(ws / "lab" / f"{EXAMPLE}.qrlab")
    assert window.workspace.root is not None
    assert window.workspace.root.resolve() == ws.resolve()
    assert window.settings.recent()[0].path == ws.resolve()  # in the recent list, first
    assert window.stack.currentWidget() is window.lab
    assert window.lab.model.selected == EXAMPLE
    current = window.lab.projects.currentItem()
    assert current is not None
    assert current.data(Qt.ItemDataRole.UserRole) == EXAMPLE
    assert current.text() == "Example portfolio lab"  # its name in words (22.13, C3)
    assert "[candidates]" in window.lab.editor.toPlainText()
    assert user.asked == []  # nothing asked


def test_the_same_workspace_already_open_only_selects(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    window = _window(User())
    window.home.open_folder(ws)
    window.go_to(window.lab)
    window.lab.show_project(EXAMPLE)
    window.lab.model.set_text(window.lab.model.text + "\n# an edit kept\n")
    window.open_project(ws / "lab" / "example-my-portfolio-lab.qrlab")
    assert window.lab.model.selected == "example-my-portfolio-lab"
    assert (
        (ws / "lab" / f"{EXAMPLE}.qrlab").read_text(encoding="utf-8").endswith("# an edit kept\n")
    )  # the unsaved edit was saved first (the user answered Save), never lost


def test_an_unsaved_edit_kept_in_the_same_workspace(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = _loose(tmp_path / "Downloads")
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    window.go_to(window.lab)
    window.lab.show_project(EXAMPLE)
    window.lab.model.set_text(window.lab.model.text + "\n# not saved\n")
    user.save_answer = None  # cancel: the edit stays, nothing else opens or is copied
    window.open_project(ws / "lab" / "example-my-portfolio-lab.qrlab")
    assert window.lab.model.selected == EXAMPLE
    user.choice = tr("start.copy_here", "en", folder=ws)
    window.open_project(loose)
    assert not (ws / "lab" / "plan.qrlab").exists()
    assert window.lab.model.dirty


def test_another_workspace_open_with_an_edit_kept(qapp: QApplication, tmp_path: Path) -> None:
    first, second = _examples(tmp_path / "a"), _examples(tmp_path / "b")
    user = User()
    window = _window(user)
    window.home.open_folder(first)
    window.go_to(window.lab)
    window.lab.show_project(EXAMPLE)
    window.lab.model.set_text(window.lab.model.text + "\n# not saved\n")
    user.save_answer = None  # the user cancels leaving the edit
    window.open_project(second / "lab" / f"{EXAMPLE}.qrlab")
    assert window.workspace.root == first  # stayed
    assert window.lab.model.dirty
    user.save_answer = "discard"
    window.open_project(second / "lab" / f"{EXAMPLE}.qrlab")
    assert window.workspace.root is not None
    assert window.workspace.root.resolve() == second.resolve()
    assert window.lab.model.selected == EXAMPLE


def test_an_invalid_project_still_opens(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    (ws / "lab" / "broken.qrlab").write_text("[project\n", encoding="utf-8")
    window = _window(User())
    window.open_project(ws / "lab" / "broken.qrlab")
    assert window.lab.model.selected == "broken"
    assert window.lab.editor.toPlainText() == "[project\n"
    window.lab.check_button.click()
    assert "cannot be read as TOML" in window.lab.message.text()


def test_a_project_that_is_not_text_is_refused(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    (ws / "lab" / "binary.qrlab").write_bytes(b"\xff\xfe\x00")
    window = _window(User())
    window.open_project(ws / "lab" / "binary.qrlab")
    assert window.lab.model.selected is None
    assert window.lab.message.text().startswith("Cannot read binary.qrlab:")
    window.lab.projects.setCurrentRow(_projects(window).index("binary"))
    item = window.lab.projects.currentItem()
    assert item is not None
    window.lab.projects.itemClicked.emit(item)  # a click in the list: the same message
    assert window.lab.model.selected is None
    assert window.lab.message.text().startswith("Cannot read binary.qrlab:")


def test_a_path_that_cannot_be_opened(qapp: QApplication, tmp_path: Path) -> None:
    window = _window(User())
    missing = tmp_path / "missing.qrlab"
    window.open_project(missing)
    assert window.stack.currentWidget() is window.home
    assert window.home.message.text() == (f"Cannot open {missing}: {missing}: no such project file")
    window.open_project(tmp_path)  # a folder, not a project
    assert window.home.message.text().startswith(f"Cannot open {tmp_path}:")


def test_a_workspace_that_cannot_be_opened(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _examples(tmp_path)
    window = _window(User())

    def refused(root: Path) -> Path:
        raise AppError("error.not_folder", folder=root)

    monkeypatch.setattr(window.workspace, "open", refused)
    window.open_project(ws / "lab" / f"{EXAMPLE}.qrlab")
    assert window.workspace.root is None
    assert window.lab.model.selected is None
    assert window.home.message.text().endswith("is not a folder.")


# ---------------------------------------------------------------------- outside a workspace
def test_copy_into_the_open_workspace(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = _loose(tmp_path / "Downloads")
    before = loose.read_bytes()
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    user.choice = tr("start.copy_here", "en", folder=ws)
    window.open_project(loose)
    assert user.asked == [tr("start.outside", "en", name="plan.qrlab")]
    assert user.options == [user.choice, tr("start.choose", "en")]
    assert (ws / "lab" / "plan.qrlab").read_bytes() == before  # byte for byte
    assert loose.read_bytes() == before  # the original is untouched, never moved
    assert window.stack.currentWidget() is window.lab
    assert window.lab.model.selected == "plan"
    assert "plan" in _projects(window)
    assert window.lab.message.text() == f"Copied {loose} into lab/ as plan.qrlab."


def test_choose_another_workspace(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    other = tmp_path / "new-ws"
    other.mkdir()
    loose = _loose(tmp_path / "Downloads")
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    user.choice, user.folder = tr("start.choose", "en"), other
    window.open_project(loose)
    assert window.workspace.root == other  # opened and completed, as Home's Open does
    assert (other / "configs").is_dir()
    assert (other / "lab" / "plan.qrlab").read_bytes() == loose.read_bytes()
    assert not (ws / "lab" / "plan.qrlab").exists()
    assert window.lab.model.selected == "plan"


def test_with_no_workspace_open_only_choose_is_offered(qapp: QApplication, tmp_path: Path) -> None:
    loose = _loose(tmp_path / "Downloads")
    user = User()
    window = _window(user)
    user.choice, user.folder = tr("start.choose", "en"), None  # the folder picker cancelled
    window.open_project(loose)
    assert user.options == [tr("start.choose", "en")]
    assert window.workspace.root is None
    user.folder = loose  # a file, not a folder: Home says so and nothing is copied
    window.open_project(loose)
    assert window.workspace.root is None
    assert window.home.message.text() == f"{loose} is not a folder."


def test_cancel_copies_nothing(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = _loose(tmp_path / "Downloads")
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    window.go_to(window.portfolios)
    user.choice = None
    window.open_project(loose)
    assert not (ws / "lab" / "plan.qrlab").exists()
    assert window.stack.currentWidget() is window.portfolios  # the app stays where it was


def test_the_same_name_and_the_same_bytes_selects_it(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = _loose(tmp_path / "Downloads", f"{EXAMPLE}.qrlab")  # the example's own bytes
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    user.choice = tr("start.copy_here", "en", folder=ws)
    files = sorted(p.name for p in (ws / "lab").iterdir())
    window.open_project(loose)
    assert sorted(p.name for p in (ws / "lab").iterdir()) == files  # nothing new
    assert window.lab.model.selected == EXAMPLE
    assert len(user.asked) == 1  # no name asked


def test_the_same_name_and_other_bytes_asks_a_new_name(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = _loose(tmp_path / "Downloads", f"{EXAMPLE}.qrlab", text="[project]\n# mine\n")
    example = (ws / "lab" / f"{EXAMPLE}.qrlab").read_bytes()
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    user.choice = tr("start.copy_here", "en", folder=ws)
    user.texts = [None]  # cancel the name: nothing copied
    window.open_project(loose)
    assert user.asked[-1] == tr("lab.import_rename", "en", name=EXAMPLE)
    assert (ws / "lab" / f"{EXAMPLE}.qrlab").read_bytes() == example  # never overwritten
    assert _selected(window) == "example-protection"  # still the one the page opened on
    # A second taken name asks again; ".qrlab" typed with the name is not doubled.
    user.texts = ["example-my-portfolio-lab", " mine.qrlab "]
    window.open_project(loose)
    assert user.asked[-1] == tr("lab.import_rename", "en", name="example-my-portfolio-lab")
    assert (ws / "lab" / "mine.qrlab").read_bytes() == loose.read_bytes()
    assert window.lab.model.selected == "mine"
    assert window.lab.message.text() == f"Copied {loose} into lab/ as mine.qrlab."
    user.texts = ["a/b"]  # a name that cannot be a file: said, and nothing copied
    window.open_project(loose)
    assert window.lab.message.text() == AppError("error.bad_name", name="'a/b'").text("en")
    assert not (ws / "lab" / "a").exists()


def test_projects_written_in_the_same_instant_open_by_name(
    qapp: QApplication, tmp_path: Path
) -> None:
    # Linux gives a whole folder of examples one time; the page opened on any of them.
    ws = _examples(tmp_path)
    window = _window(User())
    window.home.open_folder(ws)
    projects = sorted((ws / "lab").glob("*.qrlab"))
    assert len(projects) > 1
    for path in projects:
        os.utime(path, (1_800_000_000, 1_800_000_000))
    assert window.lab.model.latest() == projects[-1].stem
    os.utime(projects[0], (1_800_000_001, 1_800_000_001))  # saved later: it wins over the name
    assert window.lab.model.latest() == projects[0].stem


def test_a_copy_that_is_not_text_is_refused(qapp: QApplication, tmp_path: Path) -> None:
    ws = _examples(tmp_path)
    loose = tmp_path / "Downloads" / "binary.qrlab"
    loose.parent.mkdir()
    loose.write_bytes(b"\xff\xfe\x00")
    user = User()
    window = _window(user)
    window.home.open_folder(ws)
    user.choice = tr("start.copy_here", "en", folder=ws)
    window.open_project(loose)
    assert not (ws / "lab" / "binary.qrlab").exists()
    assert window.lab.message.text().startswith(f"Cannot copy {loose}:")


def test_importing_in_the_view_model(tmp_path: Path) -> None:
    workspace = WorkspaceViewModel()
    workspace.open(_examples(tmp_path))
    model = LabViewModel(workspace, examples_source=lambda: ROOT, now=lambda: NOW)
    loose = _loose(tmp_path / "Downloads")
    assert model.import_project(loose) == "plan"
    assert model.selected == "plan"
    assert model.import_project(loose) == "plan"  # the same bytes again: selected, not copied
    with pytest.raises(AppError, match="Cannot copy"):
        model.import_project(tmp_path / "Downloads" / "gone.qrlab")


# ---------------------------------------------------------------------- start-up
def test_start_restores_the_session_then_opens_the_project(
    qapp: QApplication, tmp_path: Path
) -> None:
    last, other = _examples(tmp_path / "a"), _examples(tmp_path / "b")
    window = _window(User())
    window.settings.remember(last)
    window.start(None)  # no project: the last workspace, as before
    assert window.workspace.root is not None
    assert window.workspace.root.resolve() == last.resolve()
    window = _window(User())
    window.settings.remember(last)
    window.start(other / "lab" / f"{EXAMPLE}.qrlab")
    assert window.workspace.root is not None
    assert window.workspace.root.resolve() == other.resolve()
    assert window.stack.currentWidget() is window.lab
    assert window.lab.model.selected == EXAMPLE
