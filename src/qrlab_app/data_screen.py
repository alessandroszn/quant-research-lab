"""The data files of the workspace: sources, ages, who reads them, and downloads."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import (
    dataset_group,
    dataset_name,
    dataset_order,
    dataset_role,
)
from qrlab.experiments.downloads import downloadable
from qrlab.experiments.guided import BlockFact, blocks_reading
from qrlab.experiments.source_terms import terms_text
from qrlab.experiments.workspace import RawFileEntry
from qrlab_app.controls import show_when
from qrlab_app.display import (
    date_text,
)
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadResult
from qrlab_app.screen_parts import age_text, data_summary, empty_note, section
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import (
    AppError,
    DataViewModel,
)
from qrlab_app.widgets import Dialogs, fill_table, striped

__all__ = ["DataScreen"]

_NAMED_READERS = 2  # a dataset read by more blocks says how many; the tooltip names them


class DataScreen(QWidget):
    """The workspace's data in plain words; the files with provenance under *Details*.

    Each dataset is shown by its name, how long ago it was updated, its source and its terms
    of use; what the workspace's analyses need and miss comes next (design note 14.6b, R11).
    The technical listing (every file, its size and SHA-256) is folded under *Details*. Files
    downloaded by hand are imported here.
    """

    def __init__(self, model: DataViewModel, dialogs: Dialogs, language: str) -> None:
        """Build the screen."""
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self._known_readers: dict[str, tuple[BlockFact, ...]] = {}
        self.plain = QTreeWidget()  # the datasets by name, under their source (design 22.9)
        self.plain.setHeaderLabels(tr("data.by_source", language).split("|"))
        self.plain.setUniformRowHeights(True)
        self.needs = QLabel("")
        self.needs.setWordWrap(True)
        self.table = striped(QTableWidget())  # the technical listing
        self.details_button = QPushButton(tr("data.details", language))
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self.table.setVisible)
        self.table.setVisible(False)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.import_button = QPushButton(tr("data.import", language))
        self.import_button.clicked.connect(self._import)
        # Downloads from the official sites, in the background (design note 14.6b, R7b).
        self.download_hint = QLabel(tr("data.download_hint", language))
        self.download_hint.setWordWrap(True)
        self.download_hint.setProperty("role", "caption")
        self.missing_button = QPushButton("")
        self.missing_button.setProperty("role", "primary")
        self.missing_button.clicked.connect(self._download_missing)
        self.refresh_data_button = QPushButton("")
        self.refresh_data_button.clicked.connect(self._download_stored)
        self.by_hand = QLabel("")
        self.by_hand.setWordWrap(True)
        self.no_source = QLabel(tr("data.no_source", language))
        self.no_source.setWordWrap(True)
        self.no_source.setProperty("role", "caption")
        self.progress = QLabel("")
        self.progress.setWordWrap(True)
        self.runner = DownloadRunner(self._downloaded, self._downloads_done)
        self._missing: tuple[str, ...] = ()
        self._stored: tuple[str, ...] = ()
        layout = QVBoxLayout(self)
        # What an analysis of the catalogue lacks, when it led here (design note 22.18, C).
        self.wanted = QLabel("")
        self.wanted.setWordWrap(True)
        self.wanted_button = QPushButton(tr("data.download_these", language))
        self.wanted_button.setProperty("role", "primary")
        self.wanted_button.clicked.connect(self._download_wanted)
        self.wanted_card = QFrame()
        self.wanted_card.setProperty("role", "card")
        wanted = QHBoxLayout(self.wanted_card)
        wanted.setContentsMargins(16, 10, 16, 10)
        wanted.addWidget(self.wanted, 1)
        wanted.addWidget(self.wanted_button)
        self._wanted: tuple[str, ...] = ()
        show_when(self.wanted_card, False)
        layout.addWidget(self.wanted_card)
        self.empty = empty_note(tr("data.empty", language))
        layout.addWidget(self.empty)
        layout.addWidget(self.summary)
        layout.addWidget(self.plain, 2)
        layout.addWidget(section(tr("data.needs", language)))
        layout.addWidget(self.needs)
        layout.addWidget(self.details_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.table, 2)
        layout.addWidget(section(tr("data.download_section", language)))
        layout.addWidget(self.download_hint)
        downloads = QHBoxLayout()
        downloads.addWidget(self.missing_button)
        downloads.addWidget(self.refresh_data_button)
        downloads.addWidget(self.import_button)
        downloads.addStretch(1)
        layout.addLayout(downloads)
        layout.addWidget(self.by_hand)
        layout.addWidget(self.no_source)
        layout.addWidget(self.progress)
        layout.addWidget(self.message)

    def _import(self) -> None:
        path = self.dialogs.pick_file(tr("data.import", self.language))
        dataset = None if path is None else self.dialogs.ask_text(tr("data.dataset", self.language))
        if path is None or dataset is None:
            return
        try:
            self.model.import_file(path, dataset)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.refresh()
        self.message.setText(
            tr("data.imported", self.language, name=path.name, dataset=dataset.strip())
        )

    def refresh(self) -> None:
        """Reload the raw store listing."""
        try:
            files = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        lang = self.language
        rows = [
            (
                f.source,
                f.dataset,
                date_text(f.retrieved_at.date(), lang),
                f.age_days,
                tr("data.latest", lang) if f.latest else "",
                f.size_bytes,
                f.sha256[:12],
                f.terms,
            )
            for f in files
        ]
        fill_table(self.table, tr("data.columns", lang).split("|"), rows, lang)
        state = self.model.state()
        self.empty.setVisible(not rows and not state.broken_link)
        if state.broken_link:  # said instead of "no data yet" (22.12, B9)
            self.message.setText(data_summary(state, lang))
        self._show_sources([f for f in files if f.latest])
        for part in (self.summary, self.plain, self.needs, self.details_button):
            part.setVisible(bool(rows))
        self.table.setVisible(bool(rows) and self.details_button.isChecked())
        self.summary.setText(data_summary(state, lang))
        needs = self.model.needs()
        lines = [
            tr("data.needs_line", lang, name=name,
               datasets=", ".join(dataset_name(d, lang) for d in missing))
            for name, missing in needs
        ]  # fmt: skip
        self.needs.setText("\n".join(lines) if lines else tr("data.needs_none", lang))
        self._show_downloads()

    def _show_sources(self, newest: Sequence[RawFileEntry]) -> None:
        """List each source, folded: its terms once, then its datasets by name (22.13, C7).

        The pieces of one series (a curve's maturities, the decades of a price index) go under
        one line. A dataset no analysis uses yet has no name in words: those are counted, not
        listed (the technical details have them all).
        """
        lang = self.language
        sources: dict[str, list[RawFileEntry]] = {}
        for f in newest:
            sources.setdefault(tr_value("source", f.source, lang), []).append(f)
        self.plain.clear()
        for source, files in sorted(sources.items()):
            terms = Counter(f.terms for f in files).most_common(1)[0][0]
            title = tr("data.source_line", lang, source=source, count=len(files))
            top = self._line(title, files, terms)
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            if terms_text(terms, lang) != terms:  # the source's own words, under the summary
                quoted = QTreeWidgetItem([tr("data.terms_line", lang, terms=terms)])
                quoted.setToolTip(0, terms)
                top.addChild(quoted)
            groups: dict[str, list[RawFileEntry]] = {}
            unused = 0
            for f in files:
                name = dataset_name(f.dataset, lang)
                if name == f.dataset:
                    unused += 1
                else:
                    groups.setdefault(dataset_group(f.dataset, lang) or name, []).append(f)
            for name, pieces in sorted(groups.items()):
                if len(pieces) == 1:
                    only = dataset_name(pieces[0].dataset, lang)
                    top.addChild(self._line(only, pieces, _other_terms(pieces, terms)))
                    continue
                line = self._line(tr("data.pieces", lang, name=name, count=len(pieces)), pieces,
                                  _other_terms(pieces, terms))  # fmt: skip
                for f in sorted(pieces, key=lambda f: dataset_order(f.dataset)):
                    line.addChild(self._line(dataset_name(f.dataset, lang), [f],
                                             _other_terms([f], terms)))  # fmt: skip
                top.addChild(line)
            if unused:
                words = "data.unused_one" if unused == 1 else "data.unused"
                rest = QTreeWidgetItem([tr(words, lang, count=unused)])
                rest.setToolTip(0, tr("data.unused_tip", lang))
                top.addChild(rest)
            self.plain.addTopLevelItem(top)
            if terms_text(terms, lang) != terms:
                self.plain.setFirstColumnSpanned(0, self.plain.indexFromItem(top), True)
        self.plain.setColumnWidth(0, 460)
        self.plain.resizeColumnToContents(1)
        self.plain.setColumnWidth(2, 220)

    def _line(self, name: str, files: Sequence[RawFileEntry], terms: str) -> QTreeWidgetItem:
        """Return a line: its name, its newest file's age, who reads it and its terms."""
        lang = self.language
        blocks = {b.id: b.name(lang) for f in files for b in self._readers(f.dataset)}
        few = len(blocks) <= _NAMED_READERS
        used = "; ".join(blocks.values()) if few else tr("data.blocks", lang, count=len(blocks))
        age = age_text(min(f.age_days for f in files), lang)
        roles = {dataset_role(f.dataset, lang) for f in files}
        role = roles.pop() if len(roles) == 1 else ""  # one role for all of them, or none said
        said = terms_text(terms, lang)
        item = QTreeWidgetItem([name, age, "; ".join(x for x in (role, used) if x), said])
        item.setToolTip(2, "\n".join(x for x in (role, *blocks.values()) if x))
        item.setToolTip(3, terms if said == terms else f"{said}\n{terms}")
        return item

    def _readers(self, dataset: str) -> tuple[BlockFact, ...]:
        """Return the blocks that read a dataset; asked once, as the catalogue never changes."""
        if dataset not in self._known_readers:
            self._known_readers[dataset] = blocks_reading(dataset)
        return self._known_readers[dataset]

    # ------------------------------------------------------------------------ downloads
    def _show_downloads(self) -> None:
        """Offer what the analyses miss and the datasets that can be updated."""
        lang = self.language
        self._missing, by_hand = self.model.missing_downloads()
        self._stored = self.model.stored_downloads()
        self.missing_button.setText(tr("data.download_missing", lang, count=len(self._missing)))
        self.refresh_data_button.setText(tr("data.download_refresh", lang,
                                            count=len(self._stored)))  # fmt: skip
        running = self.runner.running
        self.missing_button.setEnabled(bool(self._missing) and not running)
        self.refresh_data_button.setEnabled(bool(self._stored) and not running)
        names = ", ".join(dataset_name(d, lang) for d in by_hand)
        self.by_hand.setText(tr("data.by_hand", lang, datasets=names) if by_hand else "")
        self.by_hand.setVisible(bool(by_hand))

    def want(self, question: str, datasets: tuple[str, ...], *, download: bool = True) -> None:
        """Say which files an analysis lacks, with the button that downloads them.

        Those qrlab does not download are named with the others, and what to do is said below.
        ``download`` is off for a study, which wants an edition that is no longer published.
        """
        names = ", ".join(dataset_name(d, self.language) for d in datasets)
        text = tr("data.wanted", self.language, question=question, datasets=names)
        automatic, by_hand = downloadable(datasets)
        if by_hand:
            hand = ", ".join(dataset_name(d, self.language) for d in by_hand)
            text = f"{text} {tr('data.by_hand', self.language, datasets=hand)}"
        self.wanted.setText(text)
        self._wanted = automatic
        show_when(self.wanted_button, download and bool(automatic))
        self.wanted_button.setEnabled(not self.runner.running)
        show_when(self.wanted_card, True)

    def _download_wanted(self) -> None:
        self.wanted_button.setEnabled(False)
        self._start_download(self._wanted)

    def _download_missing(self) -> None:
        self._start_download(self._missing)

    def _download_stored(self) -> None:
        self._start_download(self._stored)

    def _start_download(self, datasets: tuple[str, ...]) -> None:
        self.runner.start(self.model.download_job(datasets))
        self.missing_button.setEnabled(False)
        self.refresh_data_button.setEnabled(False)
        self.progress.setText(tr("download.started", self.language, count=len(datasets)))

    def _downloaded(self, result: DownloadResult) -> None:
        name = dataset_name(result.dataset, self.language)
        key = "download.one_ok" if result.ok else "download.one_failed"
        line = tr(key, self.language, name=name, error=result.error or "")
        self.progress.setText(f"{self.progress.text()}\n{line}")

    def _downloads_done(self, results: list[DownloadResult]) -> None:
        ok = sum(r.ok for r in results)
        line = tr("download.done", self.language, ok=ok, count=len(results))
        self.progress.setText(f"{self.progress.text()}\n{line}")
        if all(r.ok for r in results if r.dataset in self._wanted):
            show_when(self.wanted_card, False)
        self.wanted_button.setEnabled(True)
        self.refresh()


def _other_terms(files: Sequence[RawFileEntry], usual: str) -> str:
    """Return the files' terms when they are not the source's usual ones, written on its line."""
    return "; ".join(sorted({f.terms for f in files} - {usual}))
