"""One app window per user: a second start hands what it was given to the first (22.12, B8).

The app takes a few seconds to appear, so a second click on its shortcut used to open a second
window on the same workspace. Now a start first claims a lock file, before it builds anything:
only one process can hold it, however close the two clicks are. (A local socket alone is not
enough: on Windows two servers can listen on one name.) The holder listens on a local socket at
once and keeps the messages that arrive until its window is ready. A later start sends the
project it was given (or an empty line), waits for the answer and quits; when no answer comes,
the first window is stuck, and the later start says so instead of ending in silence.

The self-test (``--self-test``) never takes the lock: it opens its own window on purpose.
"""

from __future__ import annotations

import ctypes
import hashlib
import sys
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path

from PySide6.QtCore import QLockFile
from PySide6.QtNetwork import QLocalServer, QLocalSocket

__all__ = ["SingleWindow", "Start", "lock_name"]

_CONNECT_MS = 300
_KNOCK_MS = 1_000
_ANSWER_MS = 15_000
"""How long a later start waits: the first may still be opening a large workspace."""


class Start(Enum):
    """What a start of the app is."""

    FIRST = "first"  # it holds the lock: open the window
    HANDED_OVER = "handed over"  # a running window took the message: quit
    NO_ANSWER = "no answer"  # a window holds the lock and does not answer


def lock_name(user: str, settings_file: Path) -> str:
    """Return the socket's name for ``user`` and the app's settings file."""
    digest = hashlib.sha256(f"{user}\n{Path(settings_file).resolve()}".encode()).hexdigest()
    return f"qrlab-app-{digest[:24]}"


class SingleWindow:
    """The lock of one user's app; the lock file is kept in ``folder``."""

    def __init__(self, name: str, folder: Path) -> None:
        self.name = name
        folder.mkdir(parents=True, exist_ok=True)
        self._lock = QLockFile(str(folder / f"{name}.lock"))
        self._lock.setStaleLockTime(0)  # stale only when its process is gone, never by age
        self._server: QLocalServer | None = None
        self._reading: list[_Reader] = []  # kept alive until each has read its line
        self._waiting: list[str] = []  # what came before the window was ready
        self._received: Callable[[str], None] | None = None

    def start(self, message: str, *, answer_ms: int = _ANSWER_MS) -> Start:
        """Claim the lock, or hand ``message`` to the window that holds it."""
        deadline = time.monotonic() + answer_ms / 1000
        while True:
            if self._lock.tryLock(0):
                self._listen()
                return Start.FIRST
            left = int((deadline - time.monotonic()) * 1000)
            if left <= 0:
                return Start.NO_ANSWER
            if self._send(message, left):
                return Start.HANDED_OVER
            time.sleep(0.05)  # the holder is about to listen, or has just gone: try again

    def deliver_to(self, received: Callable[[str], None]) -> None:
        """Call ``received`` with every later start's message, those already here included."""
        self._received = received
        waiting, self._waiting = self._waiting, []
        for message in waiting:
            received(message)

    def close(self) -> None:
        """Stop listening and give the lock back."""
        self._reading.clear()  # their sockets go with the server: nothing left to drop
        if self._server is not None:
            self._server.close()
            self._server = None
        self._lock.unlock()

    def _listen(self) -> None:
        QLocalServer.removeServer(self.name)  # a name left by a crash (on Unix)
        server = QLocalServer()
        server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        server.newConnection.connect(self._accept)
        # Kept before it listens: Qt announces a connection that is already there inside listen().
        self._server = server
        server.listen(self.name)

    def _send(self, message: str, wait_ms: int) -> bool:
        """Send ``message`` to the holder; return whether it answered."""
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(min(_CONNECT_MS, wait_ms)):
            return False
        _let_others_come_forward()
        socket.write((message + "\n").encode("utf-8"))
        socket.flush()
        deadline = time.monotonic() + wait_ms / 1000
        answered = False
        while not answered and socket.state() is QLocalSocket.LocalSocketState.ConnectedState:
            left = int((deadline - time.monotonic()) * 1000)
            if left <= 0:
                break
            answered = socket.waitForReadyRead(min(_KNOCK_MS, left))
            if not answered:
                self._knock()
        socket.disconnectFromServer()
        return answered

    def _knock(self) -> None:
        """Connect and leave: on Windows Qt now and then notices a connection only at the next."""
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        socket.waitForConnected(_CONNECT_MS)
        socket.disconnectFromServer()

    def _accept(self) -> None:
        while self._server is not None and self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            self._reading.append(_Reader(socket, self._take, self._reading))

    def _take(self, message: str) -> None:
        if self._received is None:
            self._waiting.append(message)
        else:
            self._received(message)


def _let_others_come_forward() -> None:
    """Let the first window take the foreground, which Windows gives only to the clicked one."""
    if sys.platform == "win32":
        ctypes.windll.user32.AllowSetForegroundWindow(-1)  # any process, until the next input


class _Reader:
    """Read one start's line from its connection, answer it, and let the connection go."""

    def __init__(
        self, socket: QLocalSocket, received: Callable[[str], None], keep: list[_Reader]
    ) -> None:
        self.socket, self.received, self.keep = socket, received, keep
        self.data = bytearray()
        self.done = False
        socket.readyRead.connect(self.read)
        socket.disconnected.connect(self.drop)
        if socket.bytesAvailable():
            self.read()

    def read(self) -> None:
        """Take what has arrived; a whole line is answered and passed on once."""
        self.data.extend(bytes(self.socket.readAll().data()))
        if self.done or not self.data.endswith(b"\n"):
            return
        self.done = True
        self.socket.write(b"ok\n")
        self.socket.flush()
        self.received(self.data.decode("utf-8", errors="replace").rstrip("\n"))

    def drop(self) -> None:
        """Forget the connection once the later start has closed it."""
        if self in self.keep:
            self.keep.remove(self)
            self.socket.deleteLater()
