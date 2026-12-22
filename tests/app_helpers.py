"""A window over a small invented workspace, and a user whose answers are set beforehand."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import KINDS
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import RunStarter
from qrlab_app.viewmodels import SettingsViewModel
from qrlab_app.widgets import Dialogs
from run_helpers import InlineStarter

PROJECTION = Path(__file__).parents[1] / "configs" / "experiments" / "example_projection.toml"


class FakeUser:
    """Answers every dialog from preset values and records what was opened."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self.texts: list[str | None] = []
        self.choice: str | None = None
        self.confirm_answer = True
        self.confirmed: list[str] = []
        self.save_answer: str | None = "save"
        self.asked_save: list[str] = []
        self.informed: list[str] = []
        self.opened: list[Path] = []
        self.file: Path | None = None

    def dialogs(self) -> Dialogs:
        def ask_choice(prompt: str, options: Sequence[str]) -> str | None:
            return self.choice

        def confirm(question: str) -> bool:
            self.confirmed.append(question)
            return self.confirm_answer

        def ask_save(question: str) -> str | None:
            self.asked_save.append(question)
            return self.save_answer

        return Dialogs(
            pick_folder=lambda title: self.folder,
            ask_text=lambda prompt: self.texts.pop(0),
            ask_choice=ask_choice,
            confirm=confirm,
            ask_save=ask_save,
            inform=self.informed.append,
            open_path=self.opened.append,
            pick_file=lambda title: self.file,
            pick_save_file=lambda title, name: None if self.folder is None else self.folder / name,
        )


class MemoryStore:
    """Settings kept in a dict."""

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.entries = dict(values or {})

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


def make_workspace(tmp: Path) -> Path:
    root = tmp / "ws"
    (root / "configs").mkdir(parents=True)
    (root / "results").mkdir()  # with configs/, the mark of a workspace
    text = PROJECTION.read_text(encoding="utf-8").replace("paths = 5000", "paths = 50")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "../results/projection"' + text[end + 1 :]
    (root / "configs" / "projection.toml").write_text(text, encoding="utf-8")
    content = b"raw"
    RawStore(root / "data").put(
        content,
        Provenance(
            source="ecb",
            dataset="fx",
            url="https://example.org/fx.zip",
            retrieved_at=datetime(2026, 11, 10, tzinfo=UTC),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            terms="t",
        ),
    )
    return root


def nerd(settings: SettingsViewModel) -> SettingsViewModel:
    """Choose the version with every page, unless the test's store has a choice (22.15)."""
    if settings.store.get("version") is None:
        settings.set_version("nerd")
    return settings


def make_settings(store: MemoryStore | None = None, system: str = "en_GB") -> SettingsViewModel:
    kept = store if store is not None else MemoryStore()
    return nerd(SettingsViewModel(kept, system_language=system))


def make_window(
    user: FakeUser,
    settings: SettingsViewModel | None = None,
    starter: RunStarter | None = None,
) -> MainWindow:
    """Return a window whose runs are done in this process (``run_helpers.InlineStarter``)."""
    return MainWindow(
        kinds=KINDS,
        dialogs=user.dialogs(),
        settings=settings if settings is not None else make_settings(),
        now=lambda: datetime(2026, 11, 12, tzinfo=UTC),
        starter=InlineStarter(KINDS) if starter is None else starter,
    )
