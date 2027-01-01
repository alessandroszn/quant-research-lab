"""The Data screen in plain words (design note 14.6b, step R11)."""

from __future__ import annotations

import re
import shutil
import stat
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtWidgets import QApplication, QTreeWidgetItem

from qrlab.data import ecb
from qrlab.experiments.dataset_names import dataset_group, dataset_name, dataset_order, dataset_role
from qrlab.experiments.guided import blocks_reading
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
        WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT
    ).make_examples(tmp_path, "ws")


def test_ages_in_words() -> None:
    assert age_text(0, "en") == "today"
    assert age_text(-1, "en") == "today"  # a clock a little behind the file's
    assert age_text(1, "it") == "ieri"
    assert age_text(5, "it") == "5 giorni fa"


def test_the_datasets_by_name_with_the_details_folded(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    screen = _screen(folder, "it")
    tree = screen.plain
    assert [tree.headerItem().text(c) for c in range(4)] == [
        "Fonte e dataset", "Aggiornato", "Letto da", "Termini d'uso",
    ]  # fmt: skip
    listed: dict[str, list[QTreeWidgetItem]] = {}
    for i in range(tree.topLevelItemCount()):
        source = tree.topLevelItem(i)
        assert source is not None
        assert not source.isExpanded()  # folded: one line per source (22.13, C7)
        assert source.text(3).startswith("SYNTHETIC")  # the recorded terms, once per source
        assert source.toolTip(3) == source.text(3)
        listed[source.text(0)] = source.takeChildren()
    assert list(listed) == sorted(listed)
    ecb = next(children for title, children in listed.items() if title.startswith("BCE ("))
    ecb_names = [item.text(0) for item in ecb]
    assert ecb_names == sorted(ecb_names)  # by name, the newest file of each dataset
    item = ecb[ecb_names.index("Inflazione dell'area euro, HICP (BCE)")]
    assert item.text(1) == "oggi"
    assert item.text(2).startswith("ogni valore al netto dell'inflazione in euro")
    assert item.text(3) == ""  # the source's terms, already on its line
    curve = next(i for i in ecb if "per scadenza" in i.text(0))
    pieces = [curve.child(n) for n in range(curve.childCount())]
    assert curve.text(0).endswith(f": {len(pieces)} file")
    years = [int(re.findall(r"(\d+) ann", p.text(0))[0]) for p in pieces if p is not None]
    assert years == sorted(years)  # 2 years before 10, not by name
    names = [
        leaf
        for children in listed.values()
        for item in children
        for leaf in (range(item.childCount()) if item.childCount() else [0])
    ]
    # The files no block is built on are listed too: the explain lab's two (22.19), the economy's
    # six and the areas' six (22.22).
    assert screen.summary.text().startswith(f"{len(names) - 14} serie di dati per i mattoni")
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
    assert (
        "example-future-lab: not in this working folder yet: Euro-area inflation, HICP (ECB)."
        in (lines)
    )  # the future lab always needs inflation for its real results
    missing = "not in this working folder yet: Euro-area inflation, HICP (ECB)."
    assert f"example-backtest-lab: {missing}" in lines  # it asks for real values
    assert not any(line.startswith(("odd", "broken", "example-backtest:")) for line in lines)


def test_an_empty_store_shows_only_what_to_do(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "ws"
    WorkspaceViewModel().create(folder)
    screen = _screen(folder)
    assert not screen.empty.isHidden()
    for part in (screen.summary, screen.plain, screen.needs, screen.details_button, screen.table):
        assert part.isHidden()


def test_terms_that_differ_are_on_their_own_line(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    screen = _screen(folder)
    files = [f for f in screen.model.files if f.latest and f.source == "ecb"]
    odd = replace(files[0], terms="Another licence")
    screen._show_sources([odd, *files[1:]])
    top = screen.plain.topLevelItem(0)
    assert top is not None
    assert top.text(3) == files[1].terms

    def lines(item: QTreeWidgetItem) -> list[QTreeWidgetItem]:
        inner = [item.child(n) for n in range(item.childCount())]
        return [x for i in inner if i is not None for x in (i, *lines(i))]

    assert "Another licence" in {line.text(3) for line in lines(top)}


def test_the_terms_in_italian_with_the_sources_words_under_them(
    qapp: QApplication, tmp_path: Path
) -> None:
    screen = _screen(_examples(tmp_path), "it")
    files = [f for f in screen.model.files if f.latest and f.source == "ecb"]
    screen._show_sources([replace(f, terms=ecb.TERMS) for f in files])
    top = screen.plain.topLevelItem(0)
    assert top is not None
    assert top.text(3) == "Riuso gratuito se riprodotti fedelmente, citando la BCE."
    assert top.toolTip(3) == f"{top.text(3)}\n{ecb.TERMS}"
    first = top.child(0)
    assert first is not None
    assert first.text(0) == f"Condizioni, con le parole della fonte: {ecb.TERMS}"
    assert first.isFirstColumnSpanned()


def test_who_reads_a_dataset() -> None:
    # The euro cash block is built on EONIA and the euro short-term rate; gold on its own files.
    assert "euro_cash" in [b.id for b in blocks_reading("estr")]
    assert blocks_reading("not stored") == ()
    assert dataset_role("eurofxref-hist", "it") == "ogni conversione tra valute"
    assert dataset_role("estr", "en") == ""
    assert dataset_role("EIOPA_RFR_20230131", "it") == "gli swap"
    assert dataset_name("EIOPA_RFR_20230131", "en") == (
        "Euro swap curve at the end of 01/2023 (EIOPA)"
    )
    assert dataset_group("EIOPA_RFR_20230131", "en") == "Euro swap curves, by month (EIOPA)"
    assert dataset_group("yc_aaa_spot_10y", "it") == dataset_group("yc_aaa_spot_2y", "it")
    assert dataset_group("estr", "en") is None
    assert sorted(["yc_aaa_spot_10y", "yc_aaa_spot_2y"], key=dataset_order)[0].endswith("_2y")
