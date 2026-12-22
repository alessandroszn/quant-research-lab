"""The app's screens, one module each, under the names the window and the tests use."""

from __future__ import annotations

from qrlab_app.activity_screens import HistoryScreen, QueueScreen
from qrlab_app.data_screen import DataScreen
from qrlab_app.experiment_screen import ExperimentScreen
from qrlab_app.guide_screen import GuideScreen
from qrlab_app.home_screen import HomeScreen
from qrlab_app.screen_parts import age_text
from qrlab_app.settings_screen import SettingsScreen, app_version

__all__ = [
    "DataScreen",
    "ExperimentScreen",
    "GuideScreen",
    "HistoryScreen",
    "HomeScreen",
    "QueueScreen",
    "SettingsScreen",
    "age_text",
    "app_version",
]
