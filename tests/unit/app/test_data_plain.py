"""The Data screen in plain words (design note 14.6b, step R11)."""

from __future__ import annotations

import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtWidgets import QApplication

from qrlab_app.screens import DataScreen, age_text
from qrlab_app.viewmodels import DataViewModel, HomeViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


def _dialogs() -> Dialogs:
    return Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: None, ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip


def _screen(folder: Path, language: str = "en") -> DataScreen:
    workspace = WorkspaceViewModel()
    workspace.open(folder)
    screen = DataScreen(DataViewModel(workspace, now=lambda: NOW), _dialogs(), language)
    screen.refresh()
    return screen


def _examples(tmp_path: Path) -> Path:
    return HomeViewModel(
        WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT, screens={}
    ).make_examples(tmp_path, "ws")


def test_ages_in_words() -> None:
    assert age_text(0, "en") == "today"
    assert age_text(-1, "en") == "today"  # a clock a little behind the file's
    assert age_text(1, "it") == "ieri"
    assert age_text(5, "it") == "5 giorni fa"


def test_the_datasets_by_name_with_the_details_folded(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    screen = _screen(folder, "it")
    headers = [screen.plain.horizontalHeaderItem(c).text() for c in range(4)]  # type: ignore[union-attr]
    assert headers == ["Dataset", "Aggiornato", "Fonte", "Termini d'uso"]
    names = [screen.plain.item(r, 0).text() for r in range(screen.plain.rowCount())]  # type: ignore[union-attr]
    assert "Inflazione dell'area euro, HICP (BCE)" in names
    assert names == sorted(names)  # by name, the newest file of each dataset
    row = names.index("Inflazione dell'area euro, HICP (BCE)")
    cells = [screen.plain.item(row, c).text() for c in range(4)]  # type: ignore[union-attr]
    assert cells[1:3] == ["oggi", "BCE"]
    assert cells[3].startswith("SYNTHETIC")  # the recorded terms, as they are
    assert screen.plain.item(row, 3).toolTip() == cells[3]  # type: ignore[union-attr]
    assert screen.summary.text().startswith(f"{len(names)} dataset dei mattoni")
    assert screen.needs.text() == "Ogni analisi qui ha i dati che le servono."
    assert screen.table.isHidden()  # bytes and SHA-256 under Details
    screen.details_button.click()
    assert not screen.table.isHidden()
    assert screen.table.rowCount() >= len(names)


def test_what_the_analyses_miss(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    hicp = folder / "data" / "raw" / "ecb" / "hicp_euro_area"
    for stored in hicp.iterdir():  # the store keeps its files read-only
        stored.chmod(stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(hicp)  # no inflation any more
    configs = folder / "configs"
    (configs / "broken.toml").write_text("not toml", encoding="utf-8")
    (configs / "odd.toml").write_text(
        'parameters = "not a table"\n[experiment]\nname = "odd"\nkind = "future_lab"\n',
        encoding="utf-8",
    )  # left out: the needs cannot be told
    screen = _screen(folder)
    lines = screen.needs.text().splitlines()
    assert "example-future-lab: not in this workspace yet: Euro-area inflation, HICP (ECB)." in (
        lines
    )  # the future lab always needs inflation for its real results
    assert not any(line.startswith(("odd", "broken", "example-backtest")) for line in lines)


def test_an_empty_store_shows_only_what_to_do(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "ws"
    WorkspaceViewModel().create(folder)
    screen = _screen(folder)
    assert not screen.empty.isHidden()
    for part in (screen.summary, screen.plain, screen.needs, screen.details_button, screen.table):
        assert part.isHidden()
