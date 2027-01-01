"""Start the desktop app (``qrlab-app``), or run its self-test (``--self-test WORKSPACE``).

``qrlab-app PROJECT.qrlab`` opens the app on that Portfolio Lab project: the command a double
click on a project file runs once the installer has associated ``.qrlab`` (design note 14.6c).

The analyses and the pages are imported after the start window is on screen: they take most of
the start-up time (design note 22.13).
"""

from __future__ import annotations

import getpass
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QLocale
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from qrlab_app.settings_store import QtSettingsStore
from qrlab_app.single import SingleWindow, Start, lock_name
from qrlab_app.start_window import start_window
from qrlab_app.strings import LANGUAGES, tr
from qrlab_app.theme import ICON

__all__ = ["USAGE", "main"]

USAGE = "usage: qrlab-app [PROJECT.qrlab | --self-test WORKSPACE]"


def main(argv: Sequence[str] | None = None) -> int:
    """Open the app (on a project, if given) or run the self-test; return the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--self-test":
        if len(args) != 2:
            print(USAGE, file=sys.stderr)
            return 2
        from qrlab_app.selftest import self_test

        return self_test(Path(args[1]))
    if len(args) > 1 or (args and args[0].startswith("-")):
        print(USAGE, file=sys.stderr)  # a double click gives one file; Explorer starts one each
        return 2
    return _open_window(Path(args[0]).absolute() if args else None)


def _open_window(project: Path | None) -> int:  # pragma: no cover - starts the event loop
    app = QApplication(sys.argv)
    store = QtSettingsStore.for_user()
    system = QLocale.system().name()
    chosen_language = store.get("language")
    language = "it" if system.lower().startswith("it") else "en"
    if chosen_language in LANGUAGES:
        language = str(chosen_language)
    # One window per user (22.12, B8): a later start hands its project to the first and quits.
    settings_file = Path(store.file_name)
    lock = SingleWindow(lock_name(getpass.getuser(), settings_file), settings_file.parent)
    start = lock.start("" if project is None else str(project))
    if start is Start.HANDED_OVER:
        return 0
    if start is Start.NO_ANSWER:
        QMessageBox.warning(None, tr("app.title", language), tr("start.no_answer", language))
        return 1
    app.setWindowIcon(QIcon(str(ICON)))  # the taskbar's icon
    opening = start_window(app, ICON, language)
    opening.show()
    app.processEvents()

    from qrlab.experiments.kinds import KINDS
    from qrlab_app import preferences
    from qrlab_app.main_window import AppShell
    from qrlab_app.notify import tray_notifier
    from qrlab_app.runs import ProcessStarter
    from qrlab_app.theme import apply_preferences
    from qrlab_app.viewmodels import SettingsViewModel
    from qrlab_app.widgets import default_dialogs

    settings = SettingsViewModel(store, system_language=system)
    chosen = settings.preferences()  # the app's own settings (design note 22.10d)
    preferences.use(chosen)
    apply_preferences(app, chosen)
    starter = ProcessStarter()
    shell = AppShell(
        kinds=KINDS,
        dialogs=default_dialogs(None),
        settings=settings,
        now=lambda: datetime.now(UTC),
        starter=starter,
        settings_file=store.file_name,
        notify=tray_notifier(QIcon(str(ICON)), app),
    )
    shell.window.start(project)  # the last workspace (R11), then the project double-clicked
    shell.window.show()
    opening.finish(shell.window)
    lock.deliver_to(shell.later_start)
    starter.set_ready(chosen.ready_runs == "on")  # after the window: the start stays as quick
    try:
        return int(app.exec())
    finally:
        starter.close()
