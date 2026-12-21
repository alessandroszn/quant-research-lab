"""The user's settings file. On its own because it is read before the slow imports (22.13)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

__all__ = ["QtSettingsStore"]


class QtSettingsStore:
    """Settings in an INI file through ``QSettings`` (never the Windows registry)."""

    def __init__(self, settings: QSettings) -> None:
        """Wrap ``settings``, which must use the INI format."""
        if settings.format() != QSettings.Format.IniFormat:
            raise ValueError("settings must use the INI format")
        self._settings = settings

    @classmethod
    def at(cls, path: Path) -> QtSettingsStore:
        """Use the INI file at ``path`` (tests)."""
        return cls(QSettings(str(path), QSettings.Format.IniFormat))

    @classmethod
    def for_user(cls) -> QtSettingsStore:  # pragma: no cover - writes to the user's profile
        """Use the user's file (on Windows ``%APPDATA%/qrlab/qrlab-app.ini``)."""
        return cls(
            QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "qrlab", "qrlab-app")
        )

    @property
    def file_name(self) -> str:
        """Where the settings are written."""
        return self._settings.fileName()

    def get(self, key: str) -> str | None:
        """Return the stored value or ``None``."""
        value = self._settings.value(key)
        return None if value is None else str(value)

    def set(self, key: str, value: str) -> None:
        """Store a value and write the file."""
        self._settings.setValue(key, value)
        self._settings.sync()
