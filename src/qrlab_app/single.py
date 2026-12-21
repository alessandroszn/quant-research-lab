"""One app window per user: a second start hands what it was given to the first (22.12, B8).

The app takes a few seconds to appear, so a second click on its shortcut used to open a second
window on the same workspace. Now the first window listens on a local socket named after the
user and the settings file; a later start connects, sends the project it was given (or an empty
line), and quits. The first window comes to the front and opens that project.

The self-test (``--self-test``) never takes the lock: it opens its own window on purpose.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from PySide6.QtNetwork import QLocalServer, QLocalSocket

__all__ = ["SingleWindow", "lock_name"]

_TIMEOUT_MS = 1500


def lock_name(user: str, settings_file: Path) -> str:
    """Return the socket's name for ``user`` and the app's settings file."""
    digest = hashlib.sha256(f"{user}\n{Path(settings_file).resolve()}".encode()).hexdigest()
    return f"qrlab-app-{digest[:24]}"


class SingleWindow:
    """The lock: :meth:`hand_over` in a later start, :meth:`listen` in the first."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._server: QLocalServer | None = None
        self._reading: list[_Reader] = []  # kept alive until each has read its line

    def hand_over(self, message: str) -> bool:
        """Send ``message`` to a running window; return False when there is none."""
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(_TIMEOUT_MS):
            return False
        socket.write((message + "\n").encode("utf-8"))
        socket.flush()
        socket.waitForBytesWritten(_TIMEOUT_MS)
        # Wait for the first window's answer: closing at once could lose the line on Windows.
        socket.waitForReadyRead(_TIMEOUT_MS)
        socket.disconnectFromServer()
        return True

    def listen(self, received: Callable[[str], None]) -> bool:
        """Listen for later starts; call ``received`` with each one's message."""
        server = QLocalServer()
        server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not server.listen(self.name):
            QLocalServer.removeServer(self.name)  # a name left by a crash (on Unix)
            if not server.listen(self.name):
                return False
        server.newConnection.connect(lambda: self._accept(server, received))
        self._server = server
        return True

    def close(self) -> None:
        """Stop listening."""
        if self._server is not None:
            self._server.close()
            self._server = None

    def _accept(self, server: QLocalServer, received: Callable[[str], None]) -> None:
        while server.hasPendingConnections():
            socket = server.nextPendingConnection()
            self._reading.append(_Reader(socket, received, self._reading))


class _Reader:
    """Read one start's line from its connection, then let the connection go."""

    def __init__(
        self, socket: QLocalSocket, received: Callable[[str], None], keep: list[_Reader]
    ) -> None:
        self.socket, self.received, self.keep = socket, received, keep
        self.data = bytearray()
        self.done = False
        socket.readyRead.connect(self.read)
        socket.disconnected.connect(self.finish)
        self.read()

    def read(self) -> None:
        self.data.extend(bytes(self.socket.readAll().data()))
        if self.data.endswith(b"\n"):
            self.finish()

    def finish(self) -> None:
        if self.done:
            return
        self.data.extend(bytes(self.socket.readAll().data()))
        if not self.data.endswith(b"\n"):
            if self.socket.state() == QLocalSocket.LocalSocketState.ConnectedState:
                return  # more to come
            if not self.data:
                self._drop()
                return
        self.done = True
        if self.socket.state() == QLocalSocket.LocalSocketState.ConnectedState:
            self.socket.write(b"ok\n")  # the later start may quit now
            self.socket.flush()
        self.received(self.data.decode("utf-8", errors="replace").rstrip("\n"))
        self._drop()

    def _drop(self) -> None:
        self.socket.deleteLater()
        if self in self.keep:
            self.keep.remove(self)
