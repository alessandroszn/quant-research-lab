"""One window per user: a second start hands its project to the first (22.12, B8)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from qrlab_app import single
from qrlab_app.single import SingleWindow, Start, lock_name

_START = """
import sys, time
from pathlib import Path
from PySide6.QtCore import QCoreApplication, QTimer
from qrlab_app.single import SingleWindow, Start
app = QCoreApplication([])
name, folder, message, build, wait = sys.argv[1:6]
lock = SingleWindow(name, Path(folder))
start = lock.start(message, answer_ms=int(wait))
print(start.name, flush=True)
if start is Start.FIRST:
    time.sleep(float(build))  # as long as the window takes to build
    lock.deliver_to(lambda m: (print("got", repr(m), flush=True), app.quit()))
    QTimer.singleShot(20000, app.quit)
    app.exec()
"""


def _process(name: str, folder: Path, message: str, *, build: float = 0.0, wait: int = 20000,
             ) -> subprocess.Popen[str]:  # fmt: skip
    """Start 'the app' in its own process, as a click on the shortcut does."""
    command = [sys.executable, "-c", _START, name, str(folder), message, str(build), str(wait)]
    return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)


def test_two_quick_clicks_open_one_window(tmp_path: Path) -> None:
    """Regression: both starts used to find nobody, because the first listened only once built."""
    name = lock_name("tester", tmp_path / "settings.ini")
    both = [_process(name, tmp_path, m, build=1.0) for m in ("one.qrlab", "two.qrlab")]
    lines = [p.communicate(timeout=60)[0].splitlines() for p in both]
    first, later = sorted(lines, key=len, reverse=True)
    assert later == ["HANDED_OVER"]
    other = "one.qrlab" if lines[1] is first else "two.qrlab"
    assert first == ["FIRST", f"got '{other}'"]  # kept until the window was ready


def test_a_start_that_connects_while_the_first_begins_to_listen(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: Qt announced it inside ``listen()``, before the server was kept: it was lost."""
    early = QLocalSocket()

    class Busy(QLocalServer):
        def listen(self, name: str) -> bool:  # type: ignore[override]
            listening = super().listen(name)
            early.connectToServer(name)
            assert early.waitForConnected(5_000)
            self.waitForNewConnection(5_000)  # announced before listen() returns
            return listening

    monkeypatch.setattr(single, "QLocalServer", Busy)
    first = SingleWindow(lock_name("tester", tmp_path / "settings.ini"), tmp_path)
    assert first.start("") is Start.FIRST
    received: list[str] = []
    first.deliver_to(received.append)
    early.write(b"early.qrlab\n")
    deadline = time.monotonic() + 10
    while not received and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert received == ["early.qrlab"]
    first.close()


def test_a_connection_that_goes_unnoticed_is_knocked_for(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Seen twice in some 29,000 connections on Windows: the next connection wakes the server."""
    name = lock_name("tester", tmp_path / "settings.ini")
    first = SingleWindow(name, tmp_path)
    assert first.start("") is Start.FIRST
    received: list[str] = []
    first.deliver_to(received.append)
    server = first._server
    assert server is not None
    server.blockSignals(True)  # the first connection arrives and nobody is told
    later = _process(name, tmp_path, "late.qrlab")
    deadline = time.monotonic() + 60
    while later.poll() is None and time.monotonic() < deadline:
        qapp.processEvents()
        if server.hasPendingConnections():
            server.blockSignals(False)
        time.sleep(0.01)
    assert later.communicate()[0].split() == ["HANDED_OVER"]
    assert received == ["late.qrlab"]
    first.close()


def test_a_later_start_reaches_a_running_window(qapp: QApplication, tmp_path: Path) -> None:
    name = lock_name("tester", tmp_path / "settings.ini")
    first = SingleWindow(name, tmp_path)
    assert first.start("") is Start.FIRST
    received: list[str] = []
    first.deliver_to(received.append)
    for message in ("C:/dove/è il mio.qrlab", ""):
        later = _process(name, tmp_path, message)
        deadline = time.monotonic() + 60
        while later.poll() is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert later.communicate()[0].split() == ["HANDED_OVER"]
    assert received == ["C:/dove/è il mio.qrlab", ""]
    first.close()
    again = SingleWindow(name, tmp_path)  # the first has gone: the lock is free
    assert again.start("") is Start.FIRST
    again.close()


def test_a_window_that_does_not_answer_is_said(qapp: QApplication, tmp_path: Path) -> None:
    """Regression: the later start used to quit in silence when the first was stuck."""
    name = lock_name("tester", tmp_path / "settings.ini")
    stuck = SingleWindow(name, tmp_path)
    assert stuck.start("") is Start.FIRST  # and its event loop never runs
    later = _process(name, tmp_path, "", wait=700)
    assert later.communicate(timeout=60)[0].split() == ["NO_ANSWER"]
    stuck.close()


def test_the_lock_is_per_user_and_settings_file(tmp_path: Path) -> None:
    a = lock_name("anna", tmp_path / "a.ini")
    assert a == lock_name("anna", tmp_path / "a.ini")
    assert a != lock_name("bruno", tmp_path / "a.ini")
    assert a != lock_name("anna", tmp_path / "b.ini")  # the tests' own stores never collide
    assert a.startswith("qrlab-app-")
    assert len(a) <= 40
