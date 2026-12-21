"""One window per user: a second start hands its project to the first (22.12, B8)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtWidgets import QApplication

from qrlab_app.single import SingleWindow, lock_name

_LATER_START = (
    "import sys\n"
    "from PySide6.QtCore import QCoreApplication\n"
    "from qrlab_app.single import SingleWindow\n"
    "app = QCoreApplication([])\n"
    "sys.exit(0 if SingleWindow(sys.argv[1]).hand_over(sys.argv[2]) else 1)\n"
)


def _start(name: str, message: str, app: QApplication) -> bool:
    """Start 'the app again' in another process, as a second click does, while this one runs."""
    later = subprocess.Popen([sys.executable, "-c", _LATER_START, name, message])
    deadline = time.monotonic() + 60
    while later.poll() is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert later.returncode is not None
    return later.returncode == 0


def test_a_second_start_reaches_the_first(qapp: QApplication, tmp_path: Path) -> None:
    name = lock_name("tester", tmp_path / "settings.ini")
    first = SingleWindow(name)
    received: list[str] = []
    assert first.listen(received.append)
    assert _start(name, "C:/somewhere/project.qrlab", qapp)
    assert received == ["C:/somewhere/project.qrlab"]
    assert _start(name, "", qapp)  # a start without a project only raises the window
    assert received == ["C:/somewhere/project.qrlab", ""]
    first.close()
    # Once the first has gone, a start finds nobody and opens its own window.
    assert not _start(name, "", qapp)
    assert len(received) == 2


def test_the_lock_is_per_user_and_settings_file(tmp_path: Path) -> None:
    a = lock_name("anna", tmp_path / "a.ini")
    assert a == lock_name("anna", tmp_path / "a.ini")
    assert a != lock_name("bruno", tmp_path / "a.ini")
    assert a != lock_name("anna", tmp_path / "b.ini")  # the tests' own stores never collide
    assert a.startswith("qrlab-app-")
    assert len(a) <= 40
