"""Home: what to understand today, the latest results and the working folder."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import (
    dataset_name,
)
from qrlab.experiments.workspace import RunEntry, enclosing_workspace
from qrlab_app.display import (
    readable_name,
    timestamp_text,
    utc_text,
)
from qrlab_app.screen_parts import PATH_ROLE, data_summary, section
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import (
    AppError,
    HomeViewModel,
    SettingsViewModel,
    WorkspaceViewModel,
)
from qrlab_app.widgets import Dialogs

__all__ = ["HomeScreen"]


class HomeScreen(QWidget):
    """What do you want to understand today? (design note 14.6b, R5).

    Without a workspace: open the examples (made from the files shipped with the program),
    open or create a workspace, or reopen a recent one. With one: four questions leading to
    their screens, the latest results, and the state of the building blocks' data. Every
    empty list says what to do next, next to the button that does it.
    """

    QUESTIONS = (
        ("nav.future", "home.q.future"),
        ("nav.lab", "home.q.past"),
        ("nav.risk", "home.q.risk"),
        ("nav.shocks", "home.q.shocks"),
    )
    LATEST = 5  # results shown

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        settings: SettingsViewModel,
        dialogs: Dialogs,
        language: str,
        *,
        can_leave: Callable[[], bool],
        on_change: Callable[[], None],
        home: HomeViewModel,
        go_to_key: Callable[[str], None],
        open_run: Callable[[RunEntry], None],
        run_examples: Callable[[], int],
    ) -> None:
        """Build the screen; ``can_leave`` guards a change, ``on_change`` runs after one."""
        super().__init__()
        self.workspace = workspace
        self.settings = settings
        self.dialogs = dialogs
        self.language = language
        self.can_leave = can_leave
        self.on_change = on_change
        self.model = home
        self.go_to_key = go_to_key
        self.open_run = open_run
        self.run_examples = run_examples
        self.path_label = QLabel(tr("home.none", language))
        self.path_label.setProperty("role", "workspace")
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.examples_button = QPushButton(tr("home.examples", language))
        self.examples_button.setProperty("role", "primary")
        self.open_button = QPushButton(tr("home.open", language))
        self.create_button = QPushButton(tr("home.create", language))
        self.examples_button.clicked.connect(self._examples)
        self.open_button.clicked.connect(lambda: self._choose(create=False))
        self.create_button.clicked.connect(lambda: self._choose(create=True))
        disclaimer = QLabel(tr("app.disclaimer", language))
        disclaimer.setWordWrap(True)
        disclaimer.setProperty("role", "caption")

        # The questions, each a card leading to its screen.
        self.question_buttons: list[QPushButton] = []
        questions = QGridLayout()
        for position, (key, question) in enumerate(self.QUESTIONS):
            card = QFrame()
            card.setProperty("role", "card")
            inner = QVBoxLayout(card)
            title = QLabel(tr(f"{question}.title", language))
            title.setProperty("role", "card_title")
            title.setWordWrap(True)
            text = QLabel(tr(f"{question}.text", language))
            text.setWordWrap(True)
            text.setProperty("role", "caption")
            go = QPushButton(tr("home.go", language, screen=tr(key, language)))
            go.clicked.connect(lambda _=False, k=key: self._answer(k))
            self.question_buttons.append(go)
            inner.addWidget(title)
            inner.addWidget(text)
            inner.addWidget(go, alignment=Qt.AlignmentFlag.AlignRight)  # its own width (22.11)
            questions.addWidget(card, position // 2, position % 2)
        self.need_workspace = QLabel(tr("home.need_workspace", language))
        self.need_workspace.setProperty("role", "caption")

        # The latest results, or what to do when there are none.
        self.latest = QListWidget()
        self.latest.setMaximumHeight(150)
        self.latest.itemClicked.connect(self._run_clicked)
        self.no_runs = QLabel(tr("home.no_runs", language))
        self.no_runs.setProperty("role", "caption")
        self.run_examples_button = QPushButton(tr("home.run_examples", language))
        self.run_examples_button.clicked.connect(self._run_examples)

        # The building blocks' data.
        self.data_label = QLabel("")
        self.data_label.setWordWrap(True)
        self.data_button = QPushButton(tr("home.go_data", language))
        self.data_button.clicked.connect(lambda: self.go_to_key("nav.data"))

        # Recent workspaces.
        self.recent = QListWidget()
        self.recent.setMaximumHeight(120)
        self.recent.itemClicked.connect(self._recent_clicked)
        self.no_recent = QLabel(tr("home.no_recent", language))
        self.no_recent.setProperty("role", "caption")

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(disclaimer)
        layout.addWidget(self.path_label, alignment=Qt.AlignmentFlag.AlignLeft)
        buttons = QHBoxLayout()
        for button in (self.examples_button, self.open_button, self.create_button):
            buttons.addWidget(button)
        buttons.addStretch(1)  # buttons at their own width, not stretched (22.11)
        layout.addLayout(buttons)
        layout.addWidget(self.message)
        layout.addWidget(self.need_workspace)
        layout.addLayout(questions)
        # What a workspace has: shown once one is open.
        self.opened_part = QWidget()
        opened = QVBoxLayout(self.opened_part)
        opened.setContentsMargins(0, 0, 0, 0)
        opened.addWidget(section(tr("home.latest", language)))
        opened.addWidget(self.latest)
        row = QHBoxLayout()
        row.addWidget(self.no_runs, 1)
        row.addWidget(self.run_examples_button)
        opened.addLayout(row)
        opened.addWidget(section(tr("home.data", language)))
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_label, 1)
        data_row.addWidget(self.data_button)
        opened.addLayout(data_row)
        layout.addWidget(self.opened_part)
        layout.addWidget(section(tr("home.recent", language)))
        layout.addWidget(self.recent)
        layout.addWidget(self.no_recent)
        layout.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        self.refresh()

    # ------------------------------------------------------------------------ showing
    def refresh(self) -> None:
        """Show the workspace, the questions, the latest results, the data and the recents."""
        self.refresh_recent()
        opened = self.workspace.root is not None
        for button in self.question_buttons:
            button.setEnabled(opened)
        self.need_workspace.setVisible(not opened)
        self.opened_part.setVisible(opened)
        self.latest.clear()
        runs = self.model.latest(self.LATEST) if opened else []
        for run in runs:
            item = QListWidgetItem(self._run_text(run))
            item.setData(PATH_ROLE, str(run.output_dir))
            item.setToolTip(f"{run.name}\n{utc_text(run.finished, self.language)}")
            self.latest.addItem(item)
        for (key, _), button in zip(self.QUESTIONS, self.question_buttons, strict=True):
            screen = tr(self._page(key) if opened else key, self.language)
            button.setText(tr("home.go", self.language, screen=screen))
        self.latest.setVisible(bool(runs))
        self.no_runs.setVisible(not runs)
        examples = opened and self.model.examples_to_run() > 0
        self.run_examples_button.setVisible(examples)
        self.data_label.setText(self._data_text() if opened else "")
        self.data_button.setVisible(opened)

    def _page(self, key: str) -> str:
        found = self.model.loss_answer() if key == "nav.risk" else None
        return key if found is None else "nav.try"

    def _answer(self, key: str) -> None:
        self.go_to_key(self._page(key))

    def _run_text(self, run: RunEntry) -> str:
        return tr(
            "home.run_line",
            self.language,
            name=readable_name(run.name),
            screen=self.model.screen_name(run.kind, self.language),
            when=timestamp_text(run.finished, self.language),
            status=tr_value("status", run.status, self.language),
        )

    def _data_text(self) -> str:
        state = self.model.data()
        lang = self.language
        lines = [data_summary(state, lang)]
        if state.missing:
            shown = ", ".join(dataset_name(d, lang) for d in state.missing[:3])
            lines.append(tr("home.data_missing", lang, count=len(state.missing), examples=shown))
        if state.other:
            lines.append(tr("home.data_other", lang, count=state.other))
        return "\n".join(lines)

    def refresh_recent(self) -> None:
        """List the recent workspaces; missing folders are greyed out and cannot be opened."""
        self.recent.clear()
        entries = self.settings.recent()
        for entry in entries:
            text = str(entry.path)
            item = QListWidgetItem(
                text if entry.exists else tr("home.missing", self.language, path=text)
            )
            item.setData(PATH_ROLE, text)
            if not entry.exists:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.recent.addItem(item)
        # As tall as its rows, up to the old 120 px: no large empty box (design note 22.11).
        row = self.recent.sizeHintForRow(0) if entries else 0
        self.recent.setFixedHeight(min(120, len(entries) * row + 2 * self.recent.frameWidth() + 8))
        self.recent.setVisible(bool(entries))
        self.no_recent.setVisible(not entries)

    def show_workspace(self) -> None:
        """Show the open workspace's name, and everything that depends on it.

        The pill shows the folder's name; the whole path is in its tooltip (22.12, B7).
        """
        root = self.workspace.require()
        self.path_label.setText(tr("home.current", self.language, path=root.name or str(root)))
        self.path_label.setToolTip(str(root))
        self.path_label.setAccessibleDescription(str(root))
        self.refresh()

    # ------------------------------------------------------------------------ actions
    def open_folder(self, folder: Path, *, create: bool = False) -> bool:
        """Open (or create) ``folder`` after the other screens agree to leave.

        A folder inside a workspace opens that workspace. One that is not part of any is made a
        workspace only if the user says so (design note 22.9). ``False`` when nothing was opened.
        """
        lang = self.language
        if not create and folder.is_dir() and enclosing_workspace(folder) is None:
            if not self.dialogs.confirm(tr("home.not_workspace", lang, folder=folder)):
                self.message.setText(tr("home.left_alone", lang, folder=folder))
                return False
            create = True
        if not self.can_leave():
            return False
        try:
            self.workspace.create(folder) if create else self.workspace.open(folder)
        except AppError as exc:
            self.message.setText(exc.text(lang))
            return False
        root = self.workspace.require()
        self.settings.remember(root)
        inside = root.resolve() != folder.resolve()
        self.message.setText(
            tr("home.inside", lang, chosen=folder.name, path=root) if inside else ""
        )
        self.on_change()  # shows the workspace here too: read once (design note 22.13)
        return True

    def choose(self) -> None:
        """Ask for a folder and open it (also from Settings)."""
        self._choose(create=False)

    def _choose(self, *, create: bool) -> None:
        key = "home.create" if create else "home.open"
        folder = self.dialogs.pick_folder(tr(key, self.language))
        if folder is not None:
            self.open_folder(folder, create=create)

    def _examples(self) -> None:
        """Make the example workspace in a chosen folder (or reopen it there) and open it."""
        parent = self.dialogs.pick_folder(tr("home.examples_where", self.language))
        if parent is None:
            return
        try:
            folder = self.model.make_examples(parent, tr("home.examples_folder", self.language))
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.open_folder(folder)
        if self.workspace.root == folder:
            self.message.setText(tr("home.examples_made", self.language, path=folder))

    def _run_examples(self) -> None:
        count = self.run_examples()
        self.message.setText(tr("home.queued", self.language, count=count))
        self.refresh()

    def _recent_clicked(self, item: QListWidgetItem) -> None:
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.open_folder(Path(str(item.data(PATH_ROLE))))

    def _run_clicked(self, item: QListWidgetItem) -> None:
        folder = Path(str(item.data(PATH_ROLE)))
        run = next((r for r in self.model.runs if r.output_dir == folder), None)
        if run is not None:
            self.open_run(run)
