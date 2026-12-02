"""Live signal viewer window (pyqtgraph). Use it while placing electrodes and wiring sensors.

Left: the last few seconds of filtered EMG, one trace per channel.
Right: each channel's current level, coloured by health (green ok, amber hum,
red saturated or flat); finger activations with a profile; string-reel pots;
hand orientation. The status line shows frames/s, drops and which channels to fix.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable

import numpy as np

from glove.ui.model import FINGERS, HandView, ViewerModel

OK, WARN, BAD = (60, 180, 110), (230, 170, 40), (220, 70, 70)
TRACE_COLOURS = [(99, 160, 255), (255, 140, 90), (120, 210, 140), (220, 120, 220), (240, 200, 80),
                 (90, 210, 220), (255, 110, 140), (170, 170, 255)]


def flag_colour(flags: list[str]) -> tuple[int, int, int]:
    if not flags:
        return OK
    return BAD if ("saturated" in flags or "flat" in flags) else WARN


class LiveView:
    def __init__(self, model: ViewerModel, title: str = "Air-Keyboard-Glove: live signals") -> None:
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtWidgets

        self.pg, self.model = pg, model
        self.app = pg.mkQApp(title)
        self.win = QtWidgets.QWidget()
        self.win.setWindowTitle(title)
        self.win.resize(1200, 720)
        layout = QtWidgets.QVBoxLayout(self.win)
        self.status = QtWidgets.QLabel("waiting for the glove…")
        self.status.setStyleSheet("font-size: 15px; padding: 4px;")
        layout.addWidget(self.status)
        self.plots = pg.GraphicsLayoutWidget()
        layout.addWidget(self.plots)

        self.emg = self.plots.addPlot(row=0, col=0, rowspan=4, title=f"EMG, filtered (last {model.seconds:g} s)")
        self.emg.setLabel("bottom", "seconds")
        self.emg.setMouseEnabled(x=False, y=False)
        self.emg.hideButtons()
        self.curves: list = []
        self.spacing = 200.0

        self.levels = self.plots.addPlot(row=0, col=1, title="Channel level (RMS, counts)")
        self.levels.setMouseEnabled(x=False, y=False)
        self.level_bars = None
        self.fingers = self.plots.addPlot(row=1, col=1, title="Finger activation" if model.profile is not None
                                          else "Finger activation (needs --profile)")
        self.fingers.setYRange(0, 1)
        self.fingers.setMouseEnabled(x=False, y=False)
        self.fingers.getAxis("bottom").setTicks([list(enumerate(f[:3] for f in FINGERS))])
        self.fingers.addLine(y=0.7, pen=pg.mkPen((150, 150, 150), style=pg.QtCore.Qt.PenStyle.DashLine))
        self.finger_bars = pg.BarGraphItem(x=np.arange(5), height=np.zeros(5), width=0.6, brush=OK)
        self.fingers.addItem(self.finger_bars)
        self.pots = self.plots.addPlot(row=2, col=1, title="String-reel pots (raw counts)")
        self.pots.setMouseEnabled(x=False, y=False)
        self.pots.setYRange(0, 4095)
        self.pots.getAxis("bottom").setTicks([list(enumerate(f[:3] for f in FINGERS))])
        self.pot_bars = pg.BarGraphItem(x=np.arange(5), height=np.zeros(5), width=0.6, brush=(140, 140, 220))
        self.pots.addItem(self.pot_bars)
        self.orient = pg.TextItem("hand orientation: no BNO085 data", anchor=(0, 0))
        self.orient_plot = self.plots.addPlot(row=3, col=1)
        self.orient_plot.hideAxis("left")
        self.orient_plot.hideAxis("bottom")
        self.orient_plot.addItem(self.orient)
        self.orient_plot.setXRange(0, 1)
        self.orient_plot.setYRange(0, 1)
        self.orient.setPos(0, 1)
        self.plots.ci.layout.setColumnStretchFactor(0, 3)
        self.plots.ci.layout.setColumnStretchFactor(1, 1)

    def _ensure_curves(self, n: int) -> None:
        if len(self.curves) == n:
            return
        self.emg.clear()
        self.curves = [self.emg.plot(pen=self.pg.mkPen(TRACE_COLOURS[i % 8], width=1)) for i in range(n)]
        self.emg.setDownsampling(auto=True, mode="peak")
        self.emg.setClipToView(True)
        self.levels.clear()
        self.level_bars = self.pg.BarGraphItem(x=np.arange(n), height=np.zeros(n), width=0.6, brush=OK)
        self.levels.addItem(self.level_bars)
        self.levels.getAxis("bottom").setTicks([[(i, f"ch{i + 1}") for i in range(n)]])

    def render(self, v: HandView | None) -> None:
        if v is None:
            return
        n = v.n_channels
        self._ensure_curves(n)
        # Spacing follows the size of recent bursts (settling slowly so traces don't jump);
        # each trace is clipped to its own band so a big burst never covers its neighbours.
        target = max(40.0, 2.2 * float(np.percentile(np.abs(v.traces), 99.9)))
        self.spacing += 0.1 * (target - self.spacing)
        half = 0.48 * self.spacing
        for i, c in enumerate(self.curves):
            c.setData(v.t, np.clip(v.traces[:, i], -half, half) - i * self.spacing)
        self.emg.getAxis("left").setTicks([[(-i * self.spacing, f"ch{i + 1}") for i in range(n)]])
        self.emg.setYRange(-(n - 0.5) * self.spacing, 0.5 * self.spacing, padding=0)
        self.emg.setXRange(float(v.t[0]), 0, padding=0)
        self.level_bars.setOpts(height=v.level, brushes=[self.pg.mkBrush(flag_colour(f)) for f in v.flags])
        if v.activations is not None:
            self.finger_bars.setOpts(height=v.activations,
                                     brushes=[self.pg.mkBrush(OK if a >= 0.7 else (110, 110, 110))
                                              for a in v.activations])
        if v.bend is not None:
            self.pot_bars.setOpts(height=v.bend.astype(float))
            if v.curl is not None:
                self.pots.setTitle("String-reel pots (curl, 0 open to 1 fist)")
                self.pots.setYRange(0, 1.05)
                self.pot_bars.setOpts(height=np.clip(np.nan_to_num(v.curl), 0, 1.05))
        if v.yaw_pitch is not None:
            imu = "" if v.finger_imu is None else f"\nfinger IMUs: {len(v.finger_imu)} reporting"
            self.orient.setText(f"hand yaw {v.yaw_pitch[0]:+.1f}°   pitch {v.yaw_pitch[1]:+.1f}°{imu}")
        self.status.setText(v.status() + (f" · {self.model.crc_errors} corrupted" if self.model.crc_errors else ""))

    def grab(self, path: str) -> None:
        self.win.grab().save(path)


def run_window(frames: Iterable, model: ViewerModel, duration: float | None = None,
               screenshot: str | None = None, feed_seconds: float | None = None, reader=None) -> None:
    """Open the window and keep it fed. With ``feed_seconds`` (simulator), feed that much
    data first, save ``screenshot`` and close: a quick way to see what the window shows."""
    view = LiveView(model)
    if feed_seconds is not None:
        n = 0
        for f in frames:
            model.feed(f)
            n += len(f.emg)
            if n >= feed_seconds * model.fs:
                break
        view.win.show()
        view.render(model.view())
        view.app.processEvents()
        view.render(model.view())  # second pass once layout sizes are known
        view.app.processEvents()
        if screenshot:
            view.grab(screenshot)
        view.win.close()
        return

    q: queue.Queue = queue.Queue(maxsize=20000)
    stop = threading.Event()

    def pump():
        for f in frames:
            if stop.is_set():
                return
            q.put(f)

    threading.Thread(target=pump, daemon=True).start()
    timer = view.pg.QtCore.QTimer()

    def tick():
        while True:
            try:
                model.feed(q.get_nowait())
            except queue.Empty:
                break
        if reader is not None:
            model.crc_errors = reader.crc_errors
        view.render(model.view())

    timer.timeout.connect(tick)
    timer.start(33)
    if duration is not None:
        def finish():
            if screenshot:
                view.grab(screenshot)
            view.win.close()
        view.pg.QtCore.QTimer.singleShot(int(duration * 1000), finish)
    view.win.show()
    view.app.exec()
    stop.set()
