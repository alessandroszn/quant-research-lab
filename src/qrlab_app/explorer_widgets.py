"""The *Explore* tab of the *Options* screen (design note 17.7c).

Controls for a strategy (a preset, *Sell it*, its strikes, the spot, the volatility, the rate,
the dividend yield and the days left), two charts over the spot (the value today with the
payoff at expiry, and one Greek at a time) and the readout of ``position_summary``.

Every change waits :data:`DEBOUNCE_MS` for the next one, then runs the inputs on a worker
thread (:class:`qrlab_app.explorer.ExplorerSession`, the runner's own ``run_experiment``); a
timer reads the finished run on the window's thread, where the widgets are drawn. Nothing runs
while the tab is hidden, so an app whose explorer is never opened never runs it. Only one run
is in flight: a change during a run waits for it and then runs the newest inputs, and a result
whose inputs are no longer the controls' is not drawn. The widget draws and copies; the library
computes.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.explorer import GREEKS, PRESETS
from qrlab.experiments.labels import column_label
from qrlab_app.chart_widgets import ChartView
from qrlab_app.explorer import (
    ExplorerInputs,
    ExplorerResult,
    ExplorerSession,
    greek_chart,
    readout,
    value_chart,
)
from qrlab_app.strings import tr

__all__ = ["DEBOUNCE_MS", "POLL_MS", "ExplorerView", "Submit"]

DEBOUNCE_MS = 300
"""How long the explorer waits after a change before it runs the inputs."""
POLL_MS = 50
"""How often it looks for a finished run."""
_MAX_LEGS = 3

Submit = Callable[[Callable[[], ExplorerResult]], "Future[ExplorerResult]"]
"""Start a run and return its future (a worker thread in the app; at once in the tests)."""


def _spin(low: float, high: float, decimals: int, step: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setKeyboardTracking(False)  # a typed number counts once it is finished
    return box


class _Slider(QWidget):
    """A number with its slider: the slider moves in whole steps over a fixed range."""

    def __init__(self, box: QDoubleSpinBox | QSpinBox, low: int, high: int, scale: float) -> None:
        super().__init__()
        self.box = box
        self.scale = scale
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(low, high)
        self.slider.valueChanged.connect(self._slid)
        box.valueChanged.connect(self._typed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(box)
        self._typed(box.value())

    def _slid(self, position: int) -> None:
        if isinstance(self.box, QSpinBox):
            self.box.setValue(position)
        else:
            self.box.setValue(position / self.scale)

    def _typed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * self.scale))
        self.slider.blockSignals(False)


class ExplorerView(QWidget):
    """A strategy's inputs, its two charts and its readout."""

    def __init__(
        self,
        language: str,
        on_keep: Callable[[ExplorerInputs], None],
        *,
        session: ExplorerSession | None = None,
        submit: Submit | None = None,
    ) -> None:
        """Build the controls; ``on_keep`` saves the inputs as an analysis (the screen's)."""
        super().__init__()
        self.language = language
        self.on_keep = on_keep
        self.session = session if session is not None else ExplorerSession()
        if submit is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="explorer")
            submit = self._pool.submit
        self.submit = submit
        self.future: Future[ExplorerResult] | None = None
        self.pending = False
        self.result: ExplorerResult | None = None
        self._loading = False
        self.waiting = False  # a change made while the tab was hidden

        self.preset = QComboBox()
        for key, preset in PRESETS.items():
            self.preset.addItem(preset.it if language == "it" else preset.en, key)
        self.sell = QCheckBox(tr("explore.sell", language))
        self.strikes = [_spin(0.01, 1e9, 2, 1.0) for _ in range(_MAX_LEGS)]
        self.strike_rows = [_Slider(box, 1, 1000, 1.0) for box in self.strikes]
        self.spot = _spin(0.01, 1e9, 2, 1.0)
        self.volatility = _spin(0.1, 300.0, 1, 1.0)
        self.rate = _spin(-20.0, 50.0, 2, 0.25)
        self.dividend = _spin(-20.0, 50.0, 2, 0.25)
        self.days = QSpinBox()
        self.days.setRange(1, 36500)
        self.days.setKeyboardTracking(False)
        self.greek = QComboBox()
        for greek in GREEKS:
            label = column_label("option_pricing", "position", greek)
            assert label is not None
            self.greek.addItem(label.it if language == "it" else label.en, greek)
        self.keep_button = QPushButton(tr("explore.keep", language))
        self.keep_button.clicked.connect(self._keep)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(
            [tr("explore.measure", language), tr("explore.value", language)]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        form = QFormLayout()
        row = QHBoxLayout()
        row.addWidget(self.preset, 1)
        row.addWidget(self.sell)
        form.addRow(tr("explore.strategy", language), row)
        self.strike_labels: list[QLabel] = []
        for number, widget in enumerate(self.strike_rows, start=1):
            caption = QLabel(tr("explore.strike", language, number=number))
            self.strike_labels.append(caption)
            form.addRow(caption, widget)
        form.addRow(tr("explore.spot", language), _Slider(self.spot, 1, 1000, 1.0))
        form.addRow(tr("explore.volatility", language), _Slider(self.volatility, 1, 150, 1.0))
        form.addRow(tr("explore.rate", language), self.rate)
        form.addRow(tr("explore.dividend", language), self.dividend)
        form.addRow(tr("explore.days", language), _Slider(self.days, 1, 1095, 1.0))
        form.addRow(tr("explore.greek", language), self.greek)
        intro = QLabel(tr("explore.intro", language))
        intro.setWordWrap(True)
        note = QLabel(tr("explore.face_value", language))
        note.setWordWrap(True)
        note.setProperty("role", "banner")
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(intro)
        left_layout.addLayout(form)
        left_layout.addWidget(self.table, 1)
        left_layout.addWidget(note)
        left_layout.addWidget(self.keep_button)
        left_layout.addWidget(self.status)
        # The controls scroll, so they never set the window's smallest height (at 200 % too).
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(left)
        self.charts = QVBoxLayout()
        self.value_view: ChartView | None = None
        self.greek_view: ChartView | None = None
        right = QWidget()
        right.setLayout(self.charts)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll, 2)
        layout.addWidget(right, 3)

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(DEBOUNCE_MS)
        self.debounce.timeout.connect(self.start)
        self.poller = QTimer(self)
        self.poller.setInterval(POLL_MS)
        self.poller.timeout.connect(self.poll)

        self.set_inputs(ExplorerInputs())
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.greek.currentIndexChanged.connect(self._draw)
        for box in (*self.strikes, self.spot, self.volatility, self.rate, self.dividend):
            box.valueChanged.connect(self.changed)
        self.days.valueChanged.connect(self.changed)
        self.sell.toggled.connect(self.changed)

    # ------------------------------------------------------------------------ inputs
    def inputs(self) -> ExplorerInputs:
        """Return the controls' inputs; percentages are fractions in the config."""
        key = str(self.preset.currentData())
        count = len(PRESETS[key].legs)
        return ExplorerInputs(
            preset=key,
            spot=self.spot.value(),
            strikes=tuple(box.value() for box in self.strikes[:count]),
            volatility=self.volatility.value() / 100.0,
            rate=self.rate.value() / 100.0,
            dividend_yield=self.dividend.value() / 100.0,
            days=self.days.value(),
            sell=self.sell.isChecked(),
        )

    def set_inputs(self, inputs: ExplorerInputs) -> None:
        """Show ``inputs`` in the controls, without a run for each control set."""
        self._loading = True
        try:
            self.preset.setCurrentIndex(self.preset.findData(inputs.preset))
            self.sell.setChecked(inputs.sell)
            for number, box in enumerate(self.strikes):
                shown = number < len(inputs.strikes)
                if shown:
                    box.setValue(inputs.strikes[number])
                self.strike_rows[number].setVisible(shown)
                self.strike_labels[number].setVisible(shown)
            self.spot.setValue(inputs.spot)
            self.volatility.setValue(inputs.volatility * 100.0)
            self.rate.setValue(inputs.rate * 100.0)
            self.dividend.setValue(inputs.dividend_yield * 100.0)
            self.days.setValue(inputs.days)
        finally:
            self._loading = False
        self.changed()

    def _preset_changed(self) -> None:
        if not self._loading:
            self.set_inputs(self.inputs().with_preset(str(self.preset.currentData())))

    # ------------------------------------------------------------------------ running
    def changed(self) -> None:
        """Run the inputs once the controls have been still for :data:`DEBOUNCE_MS`.

        Nothing runs while the tab is hidden: the first run waits until it is shown.
        """
        if self._loading:
            return
        if self.isVisible():
            self.debounce.start()
        else:
            self.waiting = True

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Run the inputs changed while the tab was hidden (the first time, its defaults)."""
        super().showEvent(event)
        if self.waiting:
            self.waiting = False
            self.debounce.start()

    def start(self) -> None:
        """Run the controls' inputs, or wait for the run in flight to end first."""
        if self.future is not None and not self.future.done():
            self.pending = True
            return
        self.pending = False
        inputs = self.inputs()
        self.status.setText(tr("explore.drawing", self.language))
        self.future = self.submit(lambda: self.session.run(inputs))
        self.poller.start()

    def poll(self) -> None:
        """Draw a finished run whose inputs are still the controls'; then run what changed."""
        if self.future is None or not self.future.done():
            return
        result = self.future.result()
        self.future = None
        self.poller.stop()
        if result.inputs == self.inputs():
            self.show_result(result)
        if self.pending or result.inputs != self.inputs():
            self.start()

    def show_result(self, result: ExplorerResult) -> None:
        """Draw a run's charts and readout, or its message."""
        self.result = result
        self.status.setText(result.error or "")
        rows = readout(result, self.language)
        self.table.setRowCount(len(rows))
        for number, (words, value, note) in enumerate(rows):
            for column, text in enumerate((words, value)):
                item = QTableWidgetItem(text)
                item.setToolTip(note)
                self.table.setItem(number, column, item)
        self._draw()

    def _draw(self) -> None:
        for view in (self.value_view, self.greek_view):
            if view is not None:
                self.charts.removeWidget(view)
                view.deleteLater()
        self.value_view = self.greek_view = None
        if self.result is None:
            return
        value = value_chart(self.result, self.language)
        greek = greek_chart(self.result, str(self.greek.currentData()), self.language)
        if value is not None:
            self.value_view = ChartView(value, self.language)
            self.charts.addWidget(self.value_view, 1)
        if greek is not None:
            self.greek_view = ChartView(greek, self.language)
            self.charts.addWidget(self.greek_view, 1)

    def _keep(self) -> None:
        self.on_keep(self.inputs())

    def close_session(self) -> None:
        """Remove the session's folder (when the window closes)."""
        self.session.close()
