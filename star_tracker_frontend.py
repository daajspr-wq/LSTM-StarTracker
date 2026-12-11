#!/usr/bin/env python3
"""
Star tracker guiding console - frontend (Python desktop application)
====================================================================

INSTALL
    pip install PySide6 pyqtgraph numpy websocket-client

RUN
    python star_tracker_frontend.py                                   demo: simulated camera, mount and LSTM
    python star_tracker_frontend.py --backend http://localhost:8000   real backend

WHAT THE FRONTEND EXPECTS FROM THE BACKEND
(routes and names can be changed in the settings just below)

    POST /api/connect           answer: {"camera": true, "mount": false}
         Connects the camera and the mount. One boolean per device. No password.

    POST /api/guiding/start     answer: any 2xx
         Starts the loop: get image, detect stars, preprocess, compute the error,
         train the LSTM, command the new mount position.

    POST /api/guiding/stop      answer: any 2xx

    GET  /api/status            answer: {"camera": true, "mount": true, "guiding": false}
         Optional. Lets the window recover its state when it is reopened.

    WS   /ws/guiding
         The backend sends ONE JSON text message per loop iteration:

         {
           "iteration": 128,
           "timestamp": 1794561780.52,               Unix time, seconds
           "image": "<base64 JPEG or PNG>",          latest frame (a data: URL works too)
           "stars": [{"x": 512.4, "y": 88.1}],       detected stars, pixels, origin top left
           "guide_star": {"x": 321.3, "y": 239.1},   measured centroid of the tracked star
           "target": {"x": 320.0, "y": 240.0},       where the star must stay
           "error": {"x": 1.3, "y": -0.9},           guide_star minus target, pixels
           "prediction": {"x": 321.1, "y": 239.3},   LSTM forecast of guide_star at the NEXT iteration
           "command": {"ra": -1.8, "dec": 1.1},      correction sent to the mount, arcsec
           "lstm_loss": 0.0123,                      loss of this iteration's training step
           "loop_time_ms": 248.0                     duration of this iteration
         }

         Every field is optional: a missing field only empties the graph that needs it.
         "error" is computed from guide_star and target when it is absent.
         "predicted_error": {"x": 1.1, "y": -0.7} (relative to target) is accepted
         instead of "prediction".
         "image_url": "/api/frame/128.jpg" is accepted instead of "image".

    GET  /api/guiding/latest    answer: the same JSON object, for the last iteration
         Used when TRANSPORT is "polling", or when websocket-client is not installed.
"""

import argparse
import base64
import csv
import http.client
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pyqtgraph as pg
import pyqtgraph.exporters
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

try:
    import websocket  # pip install websocket-client
except ImportError:  # the application then reads the data by HTTP polling
    websocket = None

# =====================================================================================
# 1. Settings
# =====================================================================================
API_BASE = "http://localhost:8000"
ENDPOINTS = {
    "connect": "/api/connect",
    "status": "/api/status",
    "guiding_start": "/api/guiding/start",
    "guiding_stop": "/api/guiding/stop",
    "stream": "/ws/guiding",
    "latest": "/api/guiding/latest",
}
TRANSPORT = "websocket"        # "websocket" or "polling"
POLL_INTERVAL_S = 0.25
REQUEST_TIMEOUT_S = 15.0       # connecting to hardware can be slow
STREAM_RETRY_DELAY_S = 2.0
STREAM_MAX_RETRIES = 5

# Exposure time: the one setting the frontend sends to the backend. It is asked when
# guiding starts and travels as a query parameter on the start route:
#     POST /api/guiding/start?exposure=5.0
# A backend that does not know the parameter simply ignores it (the contract says routes
# may evolve on the backend side), so this stays compatible with a plain skeleton.
EXPOSURE_S = 1.0               # value shown when the window opens, seconds
EXPOSURE_RANGE_S = (0.001, 3600.0)
EXPOSURE_STEP_S = 0.5
START_PARAM = "exposure"
FRAMES_PARAM = "frames"        # "real" (poses de la caméra) ou "simulated" (données fabriquées)
CONTROLLER_PARAM = "controller"  # "lstm" (guidage), "none" (images + prétraitement seuls)

# The three buttons of the top bar. label, controller sent to the backend, frames source,
# wording of the status line while starting.
MODES = {
    "real": ("Start guiding", None, None, "Guiding"),
    "loop": ("Loop", "none", None, "Imaging loop (no correction)"),
    "fake": ("Fake data", None, "simulated", "Guiding on simulated frames"),
}

DEFAULT_SOURCE = "demo"        # "demo" or "backend": what is selected when the window opens

COMMAND_KEYS = ("ra", "dec")   # keys read inside "command"
MOUNT_AXES = ("RA", "Dec")     # names shown for those two axes
COMMAND_UNIT = "arcsec"
COMMAND_IS_ABSOLUTE = False    # True if "command" is an absolute position: the graph then shows its change per iteration

PIXEL_CENTER_OFFSET = 0.5      # 0.5 when integer coordinates are pixel centres (numpy, OpenCV, photutils); 0 when they are pixel corners
ROLLING_WINDOW = 30            # frames used for the rolling RMS curves
TRAIL_LENGTH = 40              # past star positions drawn on the guide star view
MAX_SAMPLES = 50000            # oldest iterations are dropped beyond this
TABLE_ROWS = 200               # rows listed in the Data tab
REFRESH_MS = 100               # the display is redrawn at most every 100 ms, whatever the data rate

# Colours. One colour per thing, the same everywhere: axis 1 (X / RA), axis 2 (Y / Dec), LSTM.
SKY, PANEL, RAISE, RAISE_2, HAIRLINE, AXIS = "#0a0f24", "#0f1630", "#172042", "#212d58", "#1c2748", "#2e3b66"
INK, INK_2, INK_3 = "#eceff8", "#b4bcd6", "#7c86a8"
BLUE, ORANGE, AQUA = "#3987e5", "#d95926", "#199e70"
GOOD, CRITICAL = "#0ca30c", "#d03b3b"

pg.setConfigOptions(antialias=True, background=PANEL, foreground=INK_3, imageAxisOrder="row-major")

STYLE = f"""
QLabel {{ background: transparent; color: {INK}; }}
QLabel[role="muted"] {{ color: {INK_3}; font-size: 12px; }}
QLabel[role="secondary"] {{ color: {INK_2}; }}
QLabel[role="heading"] {{ font-weight: 600; }}
QPushButton {{ background: {RAISE}; color: {INK}; border: 1px solid {AXIS}; border-radius: 6px; padding: 7px 16px; font-weight: 600; }}
QPushButton:hover {{ background: {RAISE_2}; }}
QPushButton:disabled {{ background: {PANEL}; color: {INK_3}; border-color: {HAIRLINE}; }}
QPushButton[role="primary"] {{ background: {INK}; color: {SKY}; border-color: {INK}; min-width: 110px; }}
QPushButton[role="primary"]:hover {{ background: #ffffff; }}
QPushButton[role="primary"]:disabled {{ background: {RAISE}; color: {INK_3}; border-color: {AXIS}; }}
QPushButton[role="primary"][running="true"] {{ background: {SKY}; color: {INK}; border-color: {INK}; }}
QPushButton[role="primary"][running="true"]:hover {{ background: {RAISE_2}; }}
QPushButton[role="segment"] {{ border-radius: 0; padding: 6px 12px; font-weight: 400; color: {INK_2}; background: {SKY}; }}
QPushButton[role="segment"]:checked {{ background: {RAISE_2}; color: {INK}; font-weight: 600; }}
QPushButton[role="segment"]:disabled {{ color: {INK_3}; }}
QLineEdit {{ background: {PANEL}; color: {INK}; border: 1px solid {AXIS}; border-radius: 6px; padding: 6px 10px; }}
QLineEdit:disabled {{ color: {INK_3}; }}
QCheckBox {{ color: {INK_2}; spacing: 8px; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {HAIRLINE}; }}
QTabBar::tab {{ background: {SKY}; color: {INK_3}; padding: 9px 16px; font-weight: 600; border-bottom: 2px solid {SKY}; }}
QTabBar::tab:selected {{ color: {INK}; border-bottom: 2px solid {INK}; }}
QFrame[role="panel"] {{ background: {PANEL}; border-radius: 8px; }}
QFrame[role="rule"] {{ background: {HAIRLINE}; max-height: 1px; border: 0; }}
QTableWidget {{ background: {PANEL}; color: {INK}; gridline-color: {HAIRLINE}; border: 0; }}
QHeaderView::section {{ background: {RAISE}; color: {INK_2}; border: 0; padding: 6px 10px; font-weight: 600; }}
QToolTip {{ background: {RAISE_2}; color: {INK}; border: 1px solid {AXIS}; padding: 6px; }}
"""


# =====================================================================================
# 2. Small helpers
# =====================================================================================
def number(value):
    """A finite float, or None when the backend sent nothing usable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def point(value):
    """(x, y) from {"x": .., "y": ..}, or None."""
    if not isinstance(value, dict):
        return None
    x, y = number(value.get("x")), number(value.get("y"))
    return None if x is None or y is None else (x, y)


def finite(value):
    return value is not None and math.isfinite(value)


def plain(value, digits=2):
    return f"{value:.{digits}f}" if finite(value) else "--"


def signed(value, digits=2):
    if not finite(value):
        return "--"
    return f"{round(value, digits) + 0.0:+.{digits}f}"  # "+ 0.0" turns -0.0 into 0.0


def smart(value, with_sign=False):
    """Three significant digits or so, whatever the magnitude."""
    if not finite(value):
        return "--"
    size = abs(value)
    if size == 0:
        text = "0"
    elif size >= 100:
        text = f"{size:.0f}"
    elif size >= 10:
        text = f"{size:.1f}"
    elif size >= 1:
        text = f"{size:.2f}"
    elif size >= 0.001:
        text = f"{size:.3f}"
    else:
        text = f"{size:.1e}"
    return ("-" if value < 0 else "+" if with_sign else "") + text


def clock(seconds):
    """Elapsed time as m:ss, or h:mm:ss."""
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def nice_ceil(value):
    """Next 'round' number above value: 1, 2, 2.5, 5 or 10 times a power of ten."""
    if not value > 0:
        return 1.0
    power = 10.0 ** math.floor(math.log10(value))
    for factor in (1, 2, 2.5, 5, 10):
        if value <= factor * power:
            return factor * power
    return 10 * power


def rms(values):
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if values.size else math.nan


def with_breaks(x, y, breaks):
    """Insert a NaN before each index in 'breaks' so a curve is not joined across a pause."""
    if breaks.size == 0:
        return x, y
    return np.insert(x, breaks, x[breaks]), np.insert(y, breaks, np.nan)


def decode_image(data):
    """JPEG or PNG bytes -> 2-D uint8 array of grey levels, or None if the bytes are not an image."""
    image = QtGui.QImage.fromData(data)
    if image.isNull():
        return None
    image = image.convertToFormat(QtGui.QImage.Format.Format_Grayscale8)
    return pg.functions.ndarray_from_qimage(image).copy()


def encode_jpeg(gray):
    """2-D uint8 array -> base64 JPEG text, the form the backend sends images in."""
    height, width = gray.shape
    raw = gray.tobytes()
    image = QtGui.QImage(raw, width, height, width, QtGui.QImage.Format.Format_Grayscale8)
    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "JPG", 90)
    return base64.b64encode(bytes(buffer.data())).decode("ascii")


def attach_image_bytes(message, fetch=None):
    """Put the decoded image bytes in message["_image_bytes"] (b"" when they are unusable).

    Done in the network thread, so the window never waits for base64 decoding or a download.
    """
    data = None
    image = message.get("image")
    if isinstance(image, str) and image:
        try:
            data = base64.b64decode(image.split(",", 1)[-1] if image.startswith("data:") else image)
        except ValueError:
            data = b""
    elif isinstance(message.get("image_url"), str) and message["image_url"] and fetch is not None:
        data = fetch(message["image_url"])
    message["_image_bytes"] = data


# =====================================================================================
# 3. History: every loop iteration received
# =====================================================================================
FIELDS = ("i", "ts", "t", "ex", "ey", "em", "pex", "pey", "lstm_err", "naive_err", "loss",
          "ca", "cb", "loop", "dt", "stars", "rms", "lstm_rms", "naive_rms", "gap")
COLUMN = {name: index for index, name in enumerate(FIELDS)}


class History:
    """One row per loop iteration, one column per field, NaN where the backend sent nothing.

    i, ts, t           iteration number, Unix timestamp, seconds since the first iteration
    ex, ey, em         tracking error on X and Y, and its length (pixels)
    pex, pey           LSTM forecast for the NEXT iteration, as an error relative to the target
    lstm_err           how wrong the forecast made one iteration ago turned out to be
    naive_err          same for the naive forecast "the error will not change"
    loss, ca, cb       LSTM loss, mount correction on the two axes
    loop, dt, stars    loop time (ms), time since the previous iteration (s), detected stars
    rms, lstm_rms, naive_rms   rolling RMS of em, lstm_err and naive_err
    gap                1 on the first iteration after a (re)start: curves are cut there
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.data = np.full((1024, len(FIELDS)), np.nan)
        self.count = 0
        self.t0 = None
        self.last_command = None
        self.break_next = False  # set after a (re)start, so curves are not joined across the pause

    def __len__(self):
        return self.count

    def col(self, name, start=0):
        return self.data[start:self.count, COLUMN[name]]

    def add(self, message):
        """Store one message of the backend. Returns what the image views need."""
        ts = number(message.get("timestamp"))
        if ts is None:
            ts = time.time()
        elif ts > 1e11:  # milliseconds were sent
            ts /= 1000.0
        if self.t0 is None:
            self.t0 = ts

        previous = self.data[self.count - 1] if self.count else None
        iteration = number(message.get("iteration"))
        if iteration is None:
            iteration = previous[COLUMN["i"]] + 1 if previous is not None else 0.0
        gap = self.break_next
        self.break_next = False
        consecutive = previous is not None and not gap and iteration == previous[COLUMN["i"]] + 1

        # Error: sent by the backend, or measured star minus target.
        target, star, sent = point(message.get("target")), point(message.get("guide_star")), point(message.get("error"))
        ex = ey = math.nan
        if sent:
            ex, ey = sent
        elif target and star:
            ex, ey = star[0] - target[0], star[1] - target[1]
        if not target and star and finite(ex):
            target = (star[0] - ex, star[1] - ey)

        # LSTM forecast for the next iteration, kept as an error relative to the target.
        pex = pey = math.nan
        predicted_error, predicted = point(message.get("predicted_error")), point(message.get("prediction"))
        if predicted_error:
            pex, pey = predicted_error
        elif predicted and target:
            pex, pey = predicted[0] - target[0], predicted[1] - target[1]

        # How wrong was the forecast made one iteration ago? Same question for the naive
        # forecast "the error will not change", which the LSTM has to beat to be useful.
        lstm_err = naive_err = math.nan
        if consecutive and finite(ex) and finite(previous[COLUMN["ex"]]):
            naive_err = math.hypot(ex - previous[COLUMN["ex"]], ey - previous[COLUMN["ey"]])
            if finite(previous[COLUMN["pex"]]):
                lstm_err = math.hypot(ex - previous[COLUMN["pex"]], ey - previous[COLUMN["pey"]])

        ca = cb = math.nan
        command = message.get("command")
        if isinstance(command, dict):
            a, b = number(command.get(COMMAND_KEYS[0])), number(command.get(COMMAND_KEYS[1]))
            if COMMAND_IS_ABSOLUTE:
                if self.last_command and consecutive:
                    ca = a - self.last_command[0] if a is not None and self.last_command[0] is not None else math.nan
                    cb = b - self.last_command[1] if b is not None and self.last_command[1] is not None else math.nan
                self.last_command = (a, b)
            else:
                ca = math.nan if a is None else a
                cb = math.nan if b is None else b

        dt = ts - previous[COLUMN["ts"]] if consecutive else math.nan
        loop = number(message.get("loop_time_ms"))
        if loop is None:
            loop = dt * 1000.0 if finite(dt) and dt > 0 else math.nan

        stars = message.get("stars")
        stars = [p for p in map(point, stars) if p] if isinstance(stars, list) else None
        star_count = len(stars) if stars is not None else number(message.get("star_count"))
        loss = number(message.get("lstm_loss"))

        self._make_room()
        row = self.data[self.count]
        row[:] = np.nan
        for name, value in (("i", iteration), ("ts", ts), ("t", ts - self.t0), ("ex", ex), ("ey", ey),
                            ("em", math.hypot(ex, ey) if finite(ex) else math.nan), ("pex", pex), ("pey", pey),
                            ("lstm_err", lstm_err), ("naive_err", naive_err),
                            ("loss", math.nan if loss is None else loss), ("ca", ca), ("cb", cb), ("loop", loop),
                            ("dt", dt), ("stars", math.nan if star_count is None else star_count),
                            ("gap", 1.0 if gap else 0.0)):
            row[COLUMN[name]] = value
        self.count += 1
        tail = self.data[max(0, self.count - ROLLING_WINDOW):self.count]
        for name, source in (("rms", "em"), ("lstm_rms", "lstm_err"), ("naive_rms", "naive_err")):
            values = tail[:, COLUMN[source]]
            row[COLUMN[name]] = rms(values) if np.count_nonzero(np.isfinite(values)) >= 3 else math.nan

        return {"iteration": int(iteration), "ts": ts, "target": target, "star": star,
                "stars": np.array(stars if stars else np.empty((0, 2)), dtype=float).reshape(-1, 2),
                "ex": ex, "ey": ey}

    def _make_room(self):
        capacity = self.data.shape[0]
        if self.count < capacity:
            return
        if capacity >= MAX_SAMPLES:  # full: forget the oldest tenth
            drop = MAX_SAMPLES // 10
            self.data[:self.count - drop] = self.data[drop:self.count]
            self.count -= drop
        else:
            bigger = np.full((min(capacity * 2, MAX_SAMPLES), len(FIELDS)), np.nan)
            bigger[:capacity] = self.data
            self.data = bigger

    def window(self, span):
        """First row inside the time span (None = whole session) and the limits of the time axis."""
        if self.count == 0:
            return 0, 0.0, 60.0 if span is None else span
        t = self.col("t")
        if span is None:
            return 0, float(t[0]), max(float(t[-1]), float(t[0]) + 10.0)
        xmax = max(float(t[-1]), span)
        return int(np.searchsorted(t, xmax - span)), xmax - span, xmax

    def stats(self, start):
        """Statistics over the rows from 'start' on."""
        ex, ey, em = self.col("ex", start), self.col("ey", start), self.col("em", start)
        lstm, naive = self.col("lstm_err", start), self.col("naive_err", start)
        both = np.isfinite(lstm) & np.isfinite(naive)  # compare the two forecasts on the same iterations
        dt = self.col("dt", start)
        dt = dt[np.isfinite(dt) & (dt > 0) & (dt < 30)]
        loop, loss = self.col("loop", start), self.col("loss", start)
        loop, loss = loop[np.isfinite(loop)], loss[np.isfinite(loss)]
        seen = em[np.isfinite(em)]
        return {
            "rms_x": rms(ex), "rms_y": rms(ey), "rms": rms(em),
            "peak": float(seen.max()) if seen.size else math.nan,
            "lstm": rms(lstm[both]), "naive": rms(naive[both]),
            "loop_ms": float(loop.mean()) if loop.size else math.nan,
            "rate": float(dt.size / dt.sum()) if dt.size else math.nan,
            "loss": float(loss[-1]) if loss.size else math.nan,
        }


# =====================================================================================
# 4. Backends: the real one (HTTP + WebSocket) and the simulated one
#    Both expose the same methods and the same signals, so the window does not care
#    which one it talks to.
# =====================================================================================
class BackendError(Exception):
    pass


def normalise_address(text):
    """'localhost:8000/' -> 'http://localhost:8000'."""
    address = text.strip().rstrip("/")
    return address if "://" in address else "http://" + address


# The backend runs on this computer or on the local network: never go through a system proxy.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class BackendSignals(QtCore.QObject):
    connected = QtCore.Signal(object)       # {"camera": bool, "mount": bool}
    failed = QtCore.Signal(str, str)        # which request ("connect" or "start"), message for the user
    started = QtCore.Signal()               # the loop runs and its data is coming
    stopped = QtCore.Signal(str)            # "" or a warning for the user
    message = QtCore.Signal(object)         # one loop iteration
    stream_event = QtCore.Signal(str, int)  # "retry", "restored", "failed", "badmessage", "polling" + attempt number
    status = QtCore.Signal(object)          # answer of GET /api/status


class HttpBackend(BackendSignals):
    """Talks to the real backend. Every request runs in its own thread: the window never freezes."""

    def __init__(self, base_url):
        super().__init__()
        self.base = normalise_address(base_url)
        self._socket = None
        self._wanted = False             # True while the data stream must stay open
        self._session = 0                # goes up at every start: threads left over from an older start then end by themselves
        self._halt = threading.Event()   # set to wake up and end the waiting loops

    # ---------- requests ----------
    def connect_devices(self):
        def work():
            try:
                answer = self._request("POST", ENDPOINTS["connect"])
            except BackendError as error:
                self.failed.emit("connect", str(error))
                return
            self.connected.emit(answer if isinstance(answer, dict) else {})
        self._spawn(work)

    def probe_status(self):
        def work():
            try:
                answer = self._request("GET", ENDPOINTS["status"], timeout=3.0)
            except BackendError:
                return  # the status route is optional: nothing to report
            if isinstance(answer, dict):
                self.status.emit(answer)
        self._spawn(work)

    def start_guiding(self, attach_only=False, exposure_s=None, frames=None, controller=None):
        """Open the data stream first (so no iteration is missed), then ask the loop to start.

        attach_only=True just listens to a loop that is already running.
        exposure_s is the exposure time the backend must use for the loop; it travels in the
        URL (?exposure=5.0) because the contract's POST requests carry an empty body.
        frames="simulated" asks a backend to fabricate the frames while keeping the real
        devices connected (button "Fake data"); it travels the same way (?frames=simulated).
        """
        self._halt.clear()
        self._wanted = True
        self._session += 1
        session = self._session

        def work():
            try:
                if self._use_websocket():
                    self._open_socket(session)
                if not attach_only:
                    path = ENDPOINTS["guiding_start"]
                    query = []
                    if exposure_s is not None:
                        query.append(f"{START_PARAM}={float(exposure_s):.3f}")
                    if frames:
                        query.append(f"{FRAMES_PARAM}={frames}")
                    if controller:
                        query.append(f"{CONTROLLER_PARAM}={controller}")
                    if query:
                        path += "?" + "&".join(query)
                    self._request("POST", path)
            except BackendError as error:
                if self._alive(session):
                    self.close()
                    self.failed.emit("start", str(error))
                return
            if not self._alive(session):
                return
            if TRANSPORT == "websocket" and websocket is None:
                self.stream_event.emit("polling", 0)
            self.started.emit()
            if not self._use_websocket():
                self._poll_loop(session)
        self._spawn(work)

    def stop_guiding(self):
        def work():
            warning = ""
            try:
                self._request("POST", ENDPOINTS["guiding_stop"])
            except BackendError as error:
                warning = str(error)
            self.close()
            self.stopped.emit(warning)
        self._spawn(work)

    def close(self):
        """Stop listening to the data stream."""
        self._wanted = False
        self._halt.set()
        socket, self._socket = self._socket, None
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass

    # ---------- internals ----------
    @staticmethod
    def _spawn(work):
        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _use_websocket():
        return TRANSPORT == "websocket" and websocket is not None

    def _alive(self, session):
        """True while the data stream opened by this start is still the one in use."""
        return self._wanted and session == self._session

    def _request(self, method, path, timeout=REQUEST_TIMEOUT_S):
        url = self.base + path
        request = urllib.request.Request(url, data=b"" if method == "POST" else None, method=method,
                                         headers={"Accept": "application/json"})
        try:
            with DIRECT.open(request, timeout=timeout) as response:
                text = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                body = json.loads(error.read().decode("utf-8", "replace"))
                detail = body.get("detail") or body.get("error") or body.get("message") or ""
            except Exception:
                pass
            raise BackendError(f"{method} {path} failed with status {error.code}" + (f": {detail}" if detail else "") + ".")
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError):
                raise BackendError(f"No answer from {url} after {timeout:.0f} s.")
            raise BackendError(f"Backend unreachable at {self.base}. Start the server, or check the address.")
        try:
            return json.loads(text) if text.strip() else None
        except ValueError:
            return None

    def _fetch_image(self, url):
        if not url.lower().startswith(("http://", "https://")):
            url = self.base + url
        try:
            with DIRECT.open(url, timeout=5.0) as response:
                return response.read()
        except Exception:
            return b""

    def _deliver(self, message):
        attach_image_bytes(message, self._fetch_image)
        self.message.emit(message)

    def _open_socket(self, session):
        url = "ws" + self.base[4:] + ENDPOINTS["stream"]  # http:// -> ws://, https:// -> wss://
        try:
            socket = websocket.create_connection(url, timeout=6.0, http_no_proxy=[urllib.parse.urlsplit(url).hostname or ""])
        except Exception:
            raise BackendError(f"Could not open the data stream at {url}. Is the backend running?")
        if not self._alive(session):  # stopped while the connection was being opened
            socket.close()
            raise BackendError("The data stream is no longer needed.")
        socket.settimeout(None)  # then wait for messages as long as it takes
        self._socket = socket
        threading.Thread(target=self._read_loop, args=(socket, session), daemon=True).start()

    def _read_loop(self, socket, session):
        while True:
            try:
                opcode, data = socket.recv_data()
            except Exception:
                break
            if opcode == websocket.ABNF.OPCODE_CLOSE:
                break
            if opcode in (websocket.ABNF.OPCODE_TEXT, websocket.ABNF.OPCODE_BINARY):
                try:
                    message = json.loads(data)
                except ValueError:
                    self.stream_event.emit("badmessage", 0)
                    continue
                if isinstance(message, dict) and message:  # an empty object carries nothing
                    self._deliver(message)
        try:
            socket.close()
        except Exception:
            pass
        if self._socket is socket:  # not closed on purpose: the backend dropped the stream
            self._socket = None
            if self._alive(session):
                self._retry_socket(session)

    def _retry_socket(self, session):
        for attempt in range(1, STREAM_MAX_RETRIES + 1):
            self.stream_event.emit("retry", attempt)
            if self._halt.wait(STREAM_RETRY_DELAY_S) or not self._alive(session):
                return
            try:
                self._open_socket(session)
            except BackendError:
                if not self._alive(session):
                    return
                continue
            self.stream_event.emit("restored", 0)
            return
        if self._alive(session):
            self._wanted = False
            self.stream_event.emit("failed", 0)

    def _poll_loop(self, session):
        failures, last_key = 0, object()
        while self._alive(session):
            try:
                message = self._request("GET", ENDPOINTS["latest"], timeout=5.0)
            except BackendError:
                if not self._alive(session):
                    return
                failures += 1
                if failures > STREAM_MAX_RETRIES:
                    self._wanted = False
                    self.stream_event.emit("failed", 0)
                    return
                self.stream_event.emit("retry", failures)
            else:
                if not self._alive(session):
                    return
                if failures:
                    self.stream_event.emit("restored", 0)
                failures = 0
                if isinstance(message, dict) and message:  # null or {} = no iteration yet
                    key = message.get("iteration", message.get("timestamp"))
                    if key is None or key != last_key:  # the same iteration is never stored twice
                        last_key = key
                        self._deliver(message)
            if self._halt.wait(STREAM_RETRY_DELAY_S if failures else POLL_INTERVAL_S):
                return


class DemoBackend(BackendSignals):
    """Simulated camera, mount and LSTM, for working on the display without any hardware.

    It sends exactly the messages documented at the top of this file. The simulated LSTM
    starts untrained and learns the periodic drift of the mount in about two minutes.
    """

    WIDTH, HEIGHT, PERIOD_MS, ARCSEC_PER_PX = 640, 480, 250, 1.6
    TARGET = (320.0, 240.0)

    def __init__(self):
        super().__init__()
        layout = np.random.default_rng(20261113)  # fixed seed: the same star field at every run
        self.field = [(self.TARGET[0], self.TARGET[1], 215.0)]  # the guide star sits on the target
        while len(self.field) < 27:
            x, y = 16 + layout.random() * (self.WIDTH - 32), 16 + layout.random() * (self.HEIGHT - 32)
            if math.hypot(x - self.TARGET[0], y - self.TARGET[1]) > 46:
                self.field.append((x, y, 34 + layout.random() ** 3 * 190))
        self.noise = np.random.default_rng()
        self.k = 0
        self.clock_offset = 0.0  # tests shift the clock to fast-forward the simulation
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(self.PERIOD_MS)
        self.timer.timeout.connect(self.step)

    def connect_devices(self):
        QtCore.QTimer.singleShot(700, lambda: self.connected.emit({"camera": True, "mount": True}))

    def probe_status(self):
        pass

    def start_guiding(self, attach_only=False, exposure_s=None, frames=None, controller=None):
        self.k = 0
        self.exposure_s = EXPOSURE_S if exposure_s is None else float(exposure_s)
        self.frames_mode = frames or "real"
        self.timer.start()
        self.started.emit()
        self.step()

    def stop_guiding(self):
        self.timer.stop()
        self.stopped.emit("")

    def close(self):
        self.timer.stop()

    def skill(self, k):
        """Share of the drift the LSTM has learned to cancel after k iterations."""
        return 0.92 * (1 - math.exp(-k / 160))

    def residual(self, k):
        """Tracking error left after correction at iteration k, without atmospheric seeing."""
        t, left, tau = k * self.PERIOD_MS / 1000, 1 - self.skill(k), 2 * math.pi
        return (left * (2.6 * math.sin(tau * t / 14) + 0.7 * math.sin(tau * t / 3.7 + 1.1)),
                left * (1.5 * math.sin(tau * t / 21 + 0.6) + 0.5 * math.sin(tau * t / 5.3)))

    def step(self):
        k = self.k
        self.k += 1
        (cx, cy), (nx, ny), skill = self.residual(k), self.residual(k + 1), self.skill(k)
        ex, ey = cx + self.noise.normal(0, 0.22), cy + self.noise.normal(0, 0.22)  # atmospheric seeing
        wild = 0.7 * math.exp(-k / 55)  # an untrained network predicts badly
        pex = ex + skill * (nx - ex) + self.noise.normal(0, 1) * wild
        pey = ey + skill * (ny - ey) + self.noise.normal(0, 1) * wild
        loss = max(0.0015, (0.011 + 0.85 * math.exp(-k / 110)) * (1 + 0.12 * self.noise.normal()))
        loop_ms = 250 + 8 * self.noise.normal() + (65 if k % 47 == 46 else 0)

        frame = self.noise.normal(22.0, 3.7, (self.HEIGHT, self.WIDTH))
        detected = []
        for x, y, amplitude in self.field:
            sx, sy = x + ex, y + ey
            x0, x1 = max(0, int(sx) - 7), min(self.WIDTH, int(sx) + 9)
            y0, y1 = max(0, int(sy) - 7), min(self.HEIGHT, int(sy) + 9)
            if x0 < x1 and y0 < y1:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                frame[y0:y1, x0:x1] += amplitude * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.7 ** 2))
            if amplitude > 58:
                detected.append({"x": sx + self.noise.normal(0, 0.04), "y": sy + self.noise.normal(0, 0.04)})

        message = {
            "iteration": k,
            "timestamp": time.time() + self.clock_offset,
            "image": encode_jpeg(np.clip(frame, 0, 255).astype(np.uint8)),
            "stars": detected,
            "guide_star": {"x": self.TARGET[0] + ex, "y": self.TARGET[1] + ey},
            "target": {"x": self.TARGET[0], "y": self.TARGET[1]},
            "error": {"x": ex, "y": ey},
            "prediction": {"x": self.TARGET[0] + pex, "y": self.TARGET[1] + pey},
            "command": {"ra": -pex * self.ARCSEC_PER_PX, "dec": -pey * self.ARCSEC_PER_PX},
            "lstm_loss": loss,
            "loop_time_ms": loop_ms,
        }
        attach_image_bytes(message)
        self.message.emit(message)


# =====================================================================================
# 5. Small widgets
# =====================================================================================
class Lamp(QtWidgets.QWidget):
    """State light. Hollow ring: nothing yet. Green disc: fine. Orange disc: degraded.
    Red square: problem."""

    def __init__(self, size=12):
        super().__init__()
        self.setFixedSize(size, size)
        self.kind = "idle"

    def set_kind(self, kind):
        if kind != self.kind:
            self.kind = kind
            self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        box = QtCore.QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
        if self.kind in ("ok", "warn", "error"):
            colour = {"ok": GOOD, "warn": ORANGE, "error": CRITICAL}[self.kind]
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(colour))
            if self.kind == "error":
                painter.drawRoundedRect(box, 2, 2)
            else:
                painter.drawEllipse(box)
        else:
            painter.setPen(QtGui.QPen(QtGui.QColor(INK_3), 2))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawEllipse(box)
        painter.end()


def label(text="", role=None, size=None, bold=False):
    widget = QtWidgets.QLabel(text)
    if role:
        widget.setProperty("role", role)
    if size or bold:
        font = widget.font()
        if size:
            font.setPointSizeF(size)
        if bold:
            font.setWeight(QtGui.QFont.Weight.DemiBold)
        widget.setFont(font)
    return widget


def big_number(value, unit, points):
    """Rich text for a headline number followed by its unit."""
    text = f'<span style="font-size: {points}pt; font-weight: 600;">{value}</span>'
    return text + (f' <span style="color: {INK_2};">{unit}</span>' if unit else "")


def thin_cross():
    """Marker shape for the target position: a cross made of two hairlines."""
    path = QtGui.QPainterPath()
    path.moveTo(-0.5, 0.0)
    path.lineTo(0.5, 0.0)
    path.moveTo(0.0, -0.5)
    path.lineTo(0.0, 0.5)
    return path


def panel(layout_class=QtWidgets.QVBoxLayout, margins=(14, 12, 14, 12), spacing=6):
    frame = QtWidgets.QFrame()
    frame.setProperty("role", "panel")
    layout = layout_class(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return frame, layout


def rule():
    line = QtWidgets.QFrame()
    line.setProperty("role", "rule")
    line.setFixedHeight(1)
    return line


class Device(QtWidgets.QWidget):
    """'Camera  Connected' with its lamp."""

    def __init__(self, name):
        super().__init__()
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(7)
        self.lamp, self.state = Lamp(), label("Not connected", "muted")
        row.addWidget(self.lamp)
        row.addWidget(label(name, "secondary"))
        row.addWidget(self.state)

    def set_state(self, value):
        """value: None = never asked, True / False = answer of the backend."""
        self.lamp.set_kind("ok" if value is True else "error" if value is False else "idle")
        self.state.setText("Connected" if value is True else "Not connected")
        self.state.setProperty("role", "heading" if value is True else "muted")
        self.state.style().unpolish(self.state)
        self.state.style().polish(self.state)


class Segments(QtWidgets.QWidget):
    """A row of mutually exclusive buttons, like radio buttons."""

    chosen = QtCore.Signal(str)

    def __init__(self, options):
        super().__init__()
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.buttons = {}
        for key, text in options:
            button = QtWidgets.QPushButton(text)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setProperty("role", "segment")
            button.clicked.connect(lambda checked=False, key=key: self.chosen.emit(key))
            row.addWidget(button)
            self.buttons[key] = button

    def select(self, key):
        self.buttons[key].setChecked(True)


class Tile(QtWidgets.QFrame):
    """One headline number: label, value with its unit, and a line of context."""

    def __init__(self, title, unit="", note="", points=17):
        super().__init__()
        self.setProperty("role", "panel")
        column = QtWidgets.QVBoxLayout(self)
        column.setContentsMargins(12, 10, 12, 10)
        column.setSpacing(1)
        column.addWidget(label(title, "secondary"))
        self.unit, self.points = unit, points
        self.setMinimumWidth(136)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)  # all tiles the same width
        self.value = label(big_number("--", unit, points))
        column.addWidget(self.value)
        column.addStretch(1)
        note_row = QtWidgets.QHBoxLayout()
        note_row.setSpacing(6)
        self.lamp = Lamp(9)
        self.lamp.hide()
        self.note = label(note, "muted")
        note_row.addWidget(self.lamp)
        note_row.addWidget(self.note, 1)
        column.addLayout(note_row)

    def show_value(self, value, note=None, trend=None):
        self.value.setText(big_number(value, self.unit, self.points))
        if note is not None:
            self.note.setText(note)
        self.lamp.setVisible(trend is not None)
        if trend is not None:
            self.lamp.set_kind("ok" if trend == "good" else "error" if trend == "bad" else "idle")


class ClockAxis(pg.AxisItem):
    """Time axis labelled in elapsed minutes:seconds, with ticks on round times."""

    STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400)

    def tickSpacing(self, minVal, maxVal, size):
        span = max(maxVal - minVal, 1e-9)
        for step in self.STEPS:
            if span / step <= 6:
                return [(step, 0)]
        return [(self.STEPS[-1], 0)]

    def tickStrings(self, values, scale, spacing):
        return [clock(value) for value in values]


class DecadeAxis(pg.AxisItem):
    """Logarithmic axis that only marks the powers of ten: 0.001, 0.01, 0.1, 1..."""

    def logTickValues(self, minVal, maxVal, size, stdTicks):
        return [(1.0, [float(power) for power in range(math.ceil(minVal - 1e-9), math.floor(maxVal + 1e-9) + 1)])]


class GraphsWidget(pg.GraphicsLayoutWidget):
    """The grid of time graphs. Tells when the mouse leaves, to hide the reading line."""

    left = QtCore.Signal()

    def leaveEvent(self, event):
        self.left.emit()
        super().leaveEvent(event)


def quiet_plot(plot):
    """A plot the mouse cannot zoom or drag: its ranges are set by the program."""
    plot.setMouseEnabled(False, False)
    plot.hideButtons()
    plot.setMenuEnabled(False)
    for name in ("left", "bottom"):
        plot.getAxis(name).setPen(pg.mkPen(AXIS))
        plot.getAxis(name).setTextPen(pg.mkPen(INK_3))


# =====================================================================================
# 6. The window
# =====================================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, source=DEFAULT_SOURCE, api_base=API_BASE):
        super().__init__()
        self.setWindowTitle("Star tracker guiding console")
        screen = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, screen.width() - 40), min(900, screen.height() - 60))

        self.history = History()
        self.frame = None            # latest image, its detections and its raw bytes
        self.target = None           # last known target position, pixels
        self.camera = None           # None = never asked, True / False = answer of the backend
        self.mount = None
        self.mount_required = True   # a backend that does not say otherwise needs the mount
        self.exposure_s = EXPOSURE_S  # exposure time asked to the backend when starting
        self.connecting = False
        self.guiding = "idle"        # "idle", "starting", "running" or "stopping"
        self.mode = "real"           # "real", "loop" or "fake": which button started it
        self.span = 60.0             # seconds shown by the graphs, None = whole session
        self.source = None           # "demo" or "backend"
        self.backend = None
        self._dirty = True           # something changed since the last redraw
        self._hover = None           # mouse position over the time graphs, in scene coordinates
        self._field = 12             # half width of the guide star view, in image pixels
        self._shown_frame = {}       # which frame each image view currently displays
        self._table_drawn = 0.0
        self._image_error_shown = False
        self._polling_notice = False  # websocket-client is missing: the data is read by polling

        self._build(api_base)
        self.set_source(source)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._redraw_if_needed)
        self._timer.start(REFRESH_MS)

    # ------------------------------------------------------------------ construction
    def _build(self, api_base):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        column = QtWidgets.QVBoxLayout(root)
        column.setContentsMargins(18, 12, 18, 14)
        column.setSpacing(10)

        # Top bar: title, connection, guiding, reset, data source.
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(16)
        title = QtWidgets.QVBoxLayout()
        title.setSpacing(0)
        title.addWidget(label("Star tracker", size=16, bold=True))
        title.addWidget(label("LSTM guiding console", "muted"))
        bar.addLayout(title)
        bar.addSpacing(8)
        self.connect_button = QtWidgets.QPushButton("Connect")
        self.connect_button.clicked.connect(self.connect_devices)
        bar.addWidget(self.connect_button)
        self.camera_device, self.mount_device = Device("Camera"), Device("Mount")
        bar.addWidget(self.camera_device)
        bar.addWidget(self.mount_device)
        self.guide_button = QtWidgets.QPushButton("Start guiding")
        self.guide_button.setProperty("role", "primary")
        self.guide_button.clicked.connect(self.toggle_guiding)
        bar.addWidget(self.guide_button)
        self.loop_button = QtWidgets.QPushButton(MODES["loop"][0])
        self.loop_button.setToolTip("Images and preprocessing results only: no correction sent")
        self.loop_button.clicked.connect(lambda: self.toggle_guiding("loop"))
        bar.addWidget(self.loop_button)
        self.fake_button = QtWidgets.QPushButton(MODES["fake"][0])
        self.fake_button.setToolTip("Same loop, but the frames are fabricated while the real "
                                   "camera and mount stay connected")
        self.fake_button.clicked.connect(lambda: self.toggle_guiding("fake"))
        bar.addWidget(self.fake_button)
        bar.addSpacing(4)
        self.exposure_label = label("Exposure", "secondary")
        bar.addWidget(self.exposure_label)
        self.exposure = QtWidgets.QDoubleSpinBox()
        self.exposure.setDecimals(3)
        self.exposure.setRange(*EXPOSURE_RANGE_S)
        self.exposure.setSingleStep(EXPOSURE_STEP_S)
        self.exposure.setValue(EXPOSURE_S)
        self.exposure.setSuffix(" s")
        self.exposure.setFixedWidth(96)
        self.exposure.setToolTip("Exposure time sent to the backend when the loop starts")
        bar.addWidget(self.exposure)
        bar.addStretch(1)
        self.reset_button = QtWidgets.QPushButton("Reset data")
        self.reset_button.clicked.connect(lambda: self.reset_data(confirm=True))
        bar.addWidget(self.reset_button)
        self.source_segments = Segments([("demo", "Demo"), ("backend", "Backend")])
        self.source_segments.chosen.connect(self.set_source)
        bar.addWidget(self.source_segments)
        self.address = QtWidgets.QLineEdit(api_base)
        self.address.setFixedWidth(210)
        self.address.setToolTip("Address of the backend")
        self.address.editingFinished.connect(self._address_edited)
        bar.addWidget(self.address)
        column.addLayout(bar)

        # Status line.
        status_frame, status_row = panel(QtWidgets.QHBoxLayout, (12, 7, 12, 7), 9)
        self.status_lamp, self.status_text = Lamp(), label("", "secondary")
        self.health_lamp, self.health_text = Lamp(10), label("", "muted")
        self.demo_tag = label("Simulated data", "muted")
        status_row.addWidget(self.status_lamp)
        status_row.addWidget(self.status_text, 1)
        status_row.addWidget(self.health_lamp)
        status_row.addWidget(self.health_text)
        status_row.addWidget(self.demo_tag)
        column.addWidget(status_frame)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_graphs_tab(), "Graphs")
        self.tabs.addTab(self._build_image_tab(), "Last image")
        self.tabs.addTab(self._build_data_tab(), "Data")
        self.tabs.currentChanged.connect(self._tab_changed)
        column.addWidget(self.tabs, 1)

    def _build_graphs_tab(self):
        tab = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 0, 0)
        column.setSpacing(10)

        filters = QtWidgets.QHBoxLayout()
        filters.setSpacing(10)
        filters.addWidget(label("Time span", "secondary"))
        self.span_segments = Segments([("60", "Last minute"), ("300", "Last 5 minutes"), ("all", "Whole session")])
        self.span_segments.select("60")
        self.span_segments.chosen.connect(self._span_chosen)
        filters.addWidget(self.span_segments)
        filters.addWidget(label("Every graph and statistic below covers this span.", "muted"))
        filters.addStretch(1)
        column.addLayout(filters)

        deck = QtWidgets.QHBoxLayout()
        deck.setSpacing(12)
        column.addLayout(deck, 1)

        # ---- left: the error drawn on the image, then the scatter of the error
        side, side_column = panel()
        side.setFixedWidth(330)
        side_column.addWidget(label("Guide star and error on the image", "heading"))
        self.guide_plot = pg.PlotWidget()
        self.guide_plot.setMinimumHeight(120)
        self._build_guide_view()
        side_column.addWidget(self.guide_plot, 1)
        self.guide_caption = label("The crosshair marks the target position.", "muted")
        self.guide_caption.setWordWrap(True)
        side_column.addWidget(self.guide_caption)
        readout = QtWidgets.QGridLayout()
        readout.setVerticalSpacing(3)
        self.readouts = {}
        rows = (("x", "X error", BLUE), ("y", "Y error", ORANGE), ("total", "Star to target distance", INK),
                ("forecast", "LSTM forecast, next frame", AQUA))
        for index, (key, text, colour) in enumerate(rows):
            swatch = QtWidgets.QFrame()
            swatch.setFixedSize(14, 3)
            swatch.setStyleSheet(f"background: {colour}; border-radius: 1px;")
            readout.addWidget(swatch, index, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
            readout.addWidget(label(text, "secondary"), index, 1)
            self.readouts[key] = label("--")
            self.readouts[key].setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            self.readouts[key].setMinimumWidth(104)
            readout.addWidget(self.readouts[key], index, 2)
        readout.setColumnStretch(1, 1)
        side_column.addLayout(readout)
        side_column.addSpacing(4)
        side_column.addWidget(rule())
        side_column.addSpacing(4)
        side_column.addWidget(label("Error scatter (px)", "heading"))
        self.scatter_plot = pg.PlotWidget()
        self.scatter_plot.setMinimumHeight(120)
        self._build_scatter()
        side_column.addWidget(self.scatter_plot, 1)
        note = label("Each dot is one frame, oriented like the image. The circle is the RMS error.", "muted")
        note.setWordWrap(True)
        side_column.addWidget(note)
        deck.addWidget(side)

        # ---- right: headline numbers, then the time graphs
        bench = QtWidgets.QVBoxLayout()
        bench.setSpacing(10)
        deck.addLayout(bench, 1)
        self.tile_grid = QtWidgets.QGridLayout()
        self.tile_grid.setSpacing(8)
        self.tiles = {
            "rms": Tile("RMS tracking error", "px", "X -- px, Y -- px", points=22),  # the headline number
            "peak": Tile("Peak error", "px", "max distance to target"),
            "lstm": Tile("LSTM forecast error", "px", "RMS, one frame ahead"),
            "loss": Tile("LSTM loss", "", "latest training step"),
            "rate": Tile("Loop rate", "Hz", "loop time -- ms"),
            "frames": Tile("Frames received", "", "since the last reset"),
        }
        self._tile_columns = 0
        self._arrange_tiles()
        bench.addLayout(self.tile_grid)

        self.graphs = GraphsWidget()
        self.graphs.ci.layout.setSpacing(10)
        self.graphs.ci.layout.setContentsMargins(6, 6, 6, 6)
        self.graphs.scene().sigMouseMoved.connect(self._graphs_hovered)
        self.graphs.left.connect(self._graphs_left)
        n = ROLLING_WINDOW
        definitions = (
            ("Tracking error (px)", "px", "symmetric", 1.0, 'Needs "error", or "guide_star" and "target"',
             (("X", "ex", BLUE, 2), ("Y", "ey", ORANGE, 2))),
            ("Total error (px)", "px", "positive", 1.0, 'Needs "error", or "guide_star" and "target"',
             (("Each frame", "em", INK_3, 1), (f"RMS over {n} frames", "rms", INK, 2))),
            (f"Prediction error one frame ahead (px, RMS over {n} frames)", "px", "positive", 0.5, 'Needs "prediction" from the backend',
             (("Naive forecast (error unchanged)", "naive_rms", INK_3, 2), ("LSTM", "lstm_rms", AQUA, 2))),
            ("LSTM training loss (log scale)", "", "log", 0.0, 'Needs "lstm_loss" from the backend',
             (("Loss", "loss", AQUA, 2),)),
            (f"Mount corrections ({COMMAND_UNIT})", COMMAND_UNIT, "symmetric", 1.0, 'Needs "command" from the backend',
             ((MOUNT_AXES[0], "ca", BLUE, 2), (MOUNT_AXES[1], "cb", ORANGE, 2))),
            ("Loop time (ms)", "ms", "positive", 50.0, "Waiting for a second iteration",
             (("Loop time", "loop", INK_2, 2),)),
        )
        self.charts = []
        for index, (title, unit, scale, min_span, missing, series) in enumerate(definitions):
            axes = {"bottom": ClockAxis(orientation="bottom")}
            if scale == "log":
                axes["left"] = DecadeAxis(orientation="left")
            plot = self.graphs.addPlot(row=index // 2, col=index % 2, axisItems=axes)
            quiet_plot(plot)
            # Title on one line, legend on the next: the legend never sits on the curves.
            legend = "&nbsp;&nbsp;&nbsp;".join(f'<span style="color: {colour};">&#9632;</span> {name}' for name, _, colour, _ in series)
            plot.setTitle(f'{title}<br><span style="font-size: 8pt; color: {INK_2};">{legend if len(series) > 1 else "&nbsp;"}</span>',
                          color=INK, size="10pt")
            plot.showGrid(y=True, alpha=0.3)
            plot.getAxis("left").setWidth(48)
            if scale == "log":
                plot.setLogMode(y=True)
            if scale == "symmetric":
                plot.addLine(y=0, pen=pg.mkPen(AXIS))
            curves = []
            for name, field, colour, width in series:
                curve = plot.plot(pen=pg.mkPen(colour, width=width), name=name, connect="finite")
                curve.setDownsampling(auto=True, method="peak")
                curve.setClipToView(True)
                curves.append((curve, name, field, colour))
            reading_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(INK_3))
            reading_line.hide()
            plot.addItem(reading_line, ignoreBounds=True)
            note = pg.TextItem("", color=INK_3, anchor=(0.5, 0.5), fill=pg.mkBrush(PANEL))
            plot.addItem(note, ignoreBounds=True)
            self.charts.append({"plot": plot, "curves": curves, "unit": unit, "scale": scale, "min_span": min_span,
                                "missing": missing, "line": reading_line, "note": note,
                                "signed": scale == "symmetric"})
        for index in range(2):  # two columns of equal width
            self.graphs.ci.layout.setColumnStretchFactor(index, 1)
        self.graphs.setMinimumSize(600, 260)
        bench.addWidget(self.graphs, 1)
        return tab

    def _build_guide_view(self):
        """Zoom on the latest image around the target, with the error drawn on it."""
        plot = self.guide_plot.getPlotItem()
        quiet_plot(plot)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        view = plot.getViewBox()
        view.setAspectLocked(True)
        view.invertY(True)  # image coordinates: Y grows downwards
        view.setBackgroundColor("#04060f")
        self.guide_image = pg.ImageItem()
        self.guide_image.setPos(-PIXEL_CENTER_OFFSET, -PIXEL_CENTER_OFFSET)
        plot.addItem(self.guide_image)
        cross = pg.mkPen(236, 239, 248, 130)
        self.guide_cross = (pg.InfiniteLine(angle=90, pen=cross), pg.InfiniteLine(angle=0, pen=cross))
        for line in self.guide_cross:
            plot.addItem(line)
        self.guide_trail = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(236, 239, 248, 90))
        self.guide_total = pg.PlotCurveItem(pen=pg.mkPen(236, 239, 248, 200, width=1))
        self.guide_leg_x = pg.PlotCurveItem(pen=pg.mkPen(BLUE, width=3))    # X part of the error
        self.guide_leg_y = pg.PlotCurveItem(pen=pg.mkPen(ORANGE, width=3))  # Y part of the error
        self.guide_star = pg.ScatterPlotItem(size=15, symbol="o", pen=pg.mkPen(INK, width=1.5), brush=pg.mkBrush(None))
        self.guide_forecast = pg.ScatterPlotItem(size=13, symbol="d", pen=pg.mkPen(AQUA, width=2), brush=pg.mkBrush(None))
        for item in (self.guide_trail, self.guide_total, self.guide_leg_x, self.guide_leg_y, self.guide_star, self.guide_forecast):
            plot.addItem(item)

    def _build_scatter(self):
        plot = self.scatter_plot.getPlotItem()
        quiet_plot(plot)
        view = plot.getViewBox()
        view.setAspectLocked(True)
        view.invertY(True)  # oriented like the image
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.addLine(x=0, pen=pg.mkPen(AXIS))
        plot.addLine(y=0, pen=pg.mkPen(AXIS))
        self.scatter_dots = pg.ScatterPlotItem(
            size=5, pen=None, brush=pg.mkBrush(180, 188, 214, 105), hoverable=True, hoverSize=9,
            tip=lambda x, y, data: f"X {x:+.2f} px\nY {y:+.2f} px\nTotal {math.hypot(x, y):.2f} px")
        self.scatter_circle = QtWidgets.QGraphicsEllipseItem()
        self.scatter_circle.setPen(pg.mkPen(INK, width=1.5))
        self.scatter_latest = pg.ScatterPlotItem(size=9, pen=pg.mkPen(PANEL, width=2), brush=pg.mkBrush(INK))
        for item in (self.scatter_dots, self.scatter_circle, self.scatter_latest):
            plot.addItem(item)

    def _build_image_tab(self):
        tab = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 0, 0)
        column.setSpacing(10)
        tools = QtWidgets.QHBoxLayout()
        self.overlay_check = QtWidgets.QCheckBox("Show detected stars and error")
        self.overlay_check.setChecked(True)
        self.overlay_check.toggled.connect(self._invalidate)
        tools.addWidget(self.overlay_check)
        tools.addWidget(label("Mouse wheel to zoom, drag to move.", "muted"))
        tools.addStretch(1)
        self.save_button = QtWidgets.QPushButton("Save image")
        self.save_button.clicked.connect(lambda: self.save_image(overlay=False))
        self.save_overlay_button = QtWidgets.QPushButton("Save with overlay")
        self.save_overlay_button.clicked.connect(lambda: self.save_image(overlay=True))
        tools.addWidget(self.save_button)
        tools.addWidget(self.save_overlay_button)
        column.addLayout(tools)

        self.image_plot = pg.PlotWidget()
        self.image_plot.setBackground("#04060f")
        plot = self.image_plot.getPlotItem()
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.setMenuEnabled(False)
        view = plot.getViewBox()
        view.setAspectLocked(True)
        view.invertY(True)
        self.image_item = pg.ImageItem()
        self.image_item.setPos(-PIXEL_CENTER_OFFSET, -PIXEL_CENTER_OFFSET)
        self.image_stars = pg.ScatterPlotItem(size=16, symbol="o", pen=pg.mkPen(180, 188, 214, 210, width=1), brush=pg.mkBrush(None))
        self.image_target = pg.ScatterPlotItem(size=44, symbol=thin_cross(), pen=pg.mkPen(INK, width=1), brush=pg.mkBrush(None))
        self.image_guide = pg.ScatterPlotItem(size=26, symbol="s", pen=pg.mkPen(INK, width=1.5), brush=pg.mkBrush(None))
        self.image_text = pg.TextItem("", color=INK, anchor=(0, 0.5), fill=pg.mkBrush(4, 6, 15, 200))
        for item in (self.image_item, self.image_stars, self.image_target, self.image_guide, self.image_text):
            plot.addItem(item)
        self.image_empty = pg.TextItem("No image yet. Connect, then start guiding: the latest camera frame shows up here.",
                                       color=INK_3, anchor=(0.5, 0.5))
        plot.addItem(self.image_empty, ignoreBounds=True)
        self.image_empty.setPos(320, 240)
        view.setRange(xRange=(0, 640), yRange=(0, 480), padding=0)
        column.addWidget(self.image_plot, 1)
        self.image_meta = label("", "secondary")
        self.image_meta.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        column.addWidget(self.image_meta)
        return tab

    TABLE_COLUMNS = (
        ("Iteration", "iteration", "i", lambda v: f"{v:.0f}"),
        ("Elapsed", "elapsed_s", "t", clock),
        ("X error (px)", "error_x_px", "ex", lambda v: signed(v, 3)),
        ("Y error (px)", "error_y_px", "ey", lambda v: signed(v, 3)),
        ("Total (px)", "error_total_px", "em", lambda v: plain(v, 3)),
        ("Rolling RMS (px)", "rolling_rms_px", "rms", lambda v: plain(v, 3)),
        ("LSTM pred. error (px)", "lstm_prediction_error_px", "lstm_err", lambda v: plain(v, 3)),
        ("Naive pred. error (px)", "naive_prediction_error_px", "naive_err", lambda v: plain(v, 3)),
        ("LSTM loss", "lstm_loss", "loss", smart),
        (f"{MOUNT_AXES[0]} ({COMMAND_UNIT})", f"command_{COMMAND_KEYS[0]}", "ca", signed),
        (f"{MOUNT_AXES[1]} ({COMMAND_UNIT})", f"command_{COMMAND_KEYS[1]}", "cb", signed),
        ("Loop (ms)", "loop_time_ms", "loop", lambda v: f"{v:.0f}"),
        ("Stars", "stars_detected", "stars", lambda v: f"{v:.0f}"),
    )

    def _build_data_tab(self):
        tab = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 0, 0)
        column.setSpacing(10)
        tools = QtWidgets.QHBoxLayout()
        self.table_note = label("No data yet.", "secondary")
        tools.addWidget(self.table_note, 1)
        self.csv_button = QtWidgets.QPushButton("Export CSV")
        self.csv_button.clicked.connect(lambda: self.export_csv())
        tools.addWidget(self.csv_button)
        column.addLayout(tools)
        self.table = QtWidgets.QTableWidget(0, len(self.TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([entry[0] for entry in self.TABLE_COLUMNS])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        column.addWidget(self.table, 1)
        return tab

    def _arrange_tiles(self):
        columns = 6 if self.width() >= 1300 else 3
        if columns != self._tile_columns:
            self._tile_columns = columns
            for index, tile in enumerate(self.tiles.values()):
                self.tile_grid.addWidget(tile, index // columns, index % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "tile_grid"):
            self._arrange_tiles()

    # ------------------------------------------------------------------ status and controls
    def say(self, text, kind="info"):
        """One line telling the user what is going on. kind: "info", "ok", "error" or "busy"."""
        self.status_text.setText(text)
        self.status_lamp.set_kind({"ok": "ok", "error": "error"}.get(kind, "idle"))

    def _update_controls(self):
        self.camera_device.set_state(self.camera)
        self.mount_device.set_state(self.mount)
        ready, idle = self.camera is True and (self.mount is True or not self.mount_required), self.guiding == "idle"
        self.connect_button.setEnabled(idle and not self.connecting)
        self.connect_button.setText("Connecting..." if self.connecting else "Reconnect" if ready else "Connect")
        for button, mode in ((self.guide_button, "real"), (self.loop_button, "loop"),
                             (self.fake_button, "fake")):
            active = getattr(self, "mode", "real") == mode
            running = self.guiding in ("running", "starting", "stopping")
            button.setEnabled(not self.connecting and (ready or not idle) and (active or idle))
            if running and active:
                button.setText({"starting": "Starting...", "running": "Stop",
                                "stopping": "Stopping..."}[self.guiding])
            elif running:
                button.setText(MODES[mode][0])
            else:
                button.setText(MODES[mode][0])
        self.guide_button.setToolTip("" if ready or not idle else
                                     ("Connect the camera first" if not self.mount_required
                                      else "Connect the camera and the mount first"))
        self.exposure.setEnabled(idle and not self.connecting)
        self.exposure_label.setEnabled(idle and not self.connecting)
        self.guide_button.setProperty("running", "true" if self.guiding == "running" else "false")
        self.guide_button.style().unpolish(self.guide_button)
        self.guide_button.style().polish(self.guide_button)
        self.source_segments.setEnabled(idle and not self.connecting)
        self.source_segments.select(self.source)
        self.address.setVisible(self.source == "backend")
        self.address.setEnabled(idle and not self.connecting)
        self.demo_tag.setVisible(self.source == "demo")

    def set_source(self, source):
        """Switch between the simulated backend ("demo") and the real one ("backend")."""
        if source == self.source:
            return
        if self.guiding != "idle" or self.connecting:
            self._update_controls()
            return
        if self.source == "backend" and len(self.history):
            self.say("Export or reset the recorded data before switching to the demo, so real and simulated "
                     "measurements never mix.", "error")
            self._update_controls()
            return
        self.source = source
        self._clear_data()
        self._use_backend(DemoBackend() if source == "demo" else HttpBackend(self.address.text()))

    def _use_backend(self, backend):
        """Replace the backend object and listen to its signals."""
        if self.backend is not None:
            self.backend.close()
            self.backend.blockSignals(True)
        self.backend, self.camera, self.mount = backend, None, None
        backend.connected.connect(self._on_connected)
        backend.failed.connect(self._on_failed)
        backend.started.connect(self._on_started)
        backend.stopped.connect(self._on_stopped)
        backend.message.connect(self._on_message)
        backend.stream_event.connect(self._on_stream_event)
        backend.status.connect(self._on_status)
        self._update_controls()
        if self.source == "demo":
            self.say("Demo: simulated camera, mount and LSTM. Press Connect, then Start guiding.")
        else:
            self.address.setText(backend.base)
            self.say(f"Backend at {backend.base}. Press Connect.")
            backend.probe_status()

    def _address_edited(self):
        """The backend address was changed: talk to the new address, keep the data on screen."""
        if self.source != "backend" or self.guiding != "idle" or self.connecting:
            return
        if normalise_address(self.address.text()) != self.backend.base:
            self._use_backend(HttpBackend(self.address.text()))
        self.address.setText(self.backend.base)

    def _span_chosen(self, key):
        self.span = None if key == "all" else float(key)
        self._invalidate()

    def _tab_changed(self, index):
        self._graphs_left()
        self._table_drawn = 0.0
        self._invalidate()

    # ------------------------------------------------------------------ actions
    def connect_devices(self):
        if self.connecting or self.guiding != "idle":
            return
        self.connecting = True
        self.say("Connecting to the camera and the mount...", "busy")
        self._update_controls()
        self.backend.connect_devices()

    def _on_connected(self, answer):
        self.connecting = False
        self.camera, self.mount = answer.get("camera") is True, answer.get("mount") is True
        self.mount_required = answer.get("mount_required", True) is not False
        if self.camera and (self.mount or not self.mount_required):
            note = "Camera and mount connected. " if self.mount else \
                "Camera connected (this backend does not need the mount). "
            self.say(note + "Ready to guide.", "ok")
        else:
            missing = " and ".join(name for name, ok in (("camera", self.camera), ("mount", self.mount))
                                   if not ok and not (name == "mount" and not self.mount_required))
            self.say(f"The {missing} did not connect. Check the cable and the power, then press Connect again.", "error")
        self._update_controls()

    def _on_failed(self, request, text):
        if request == "connect":
            self.connecting = False
            self.camera = self.mount = None
        else:
            self.guiding = "idle"
        self.say(text, "error")
        self._update_controls()

    def toggle_guiding(self, mode="real"):
        """Start (or stop) one of the three loops: real, loop (measure only) or fake frames."""
        mode = mode if isinstance(mode, str) and mode in MODES else "real"   # clicked(bool)
        if self.guiding == "idle":
            self.mode = mode
            self.guiding = "starting"
            self.exposure_s = float(self.exposure.value())
            self.frames_mode = MODES[mode][2] or "real"
            self.history.break_next = True
            label, controller, frames, wording = MODES[mode]
            self.say(f"{wording} at {self.exposure_s:.3f} s per frame...", "busy")
            self._update_controls()
            self.backend.start_guiding(exposure_s=self.exposure_s, frames=frames,
                                       controller=controller)
        elif self.guiding == "running":
            self.guiding = "stopping"
            self.say("Stopping the loop...", "busy")
            self._update_controls()
            self.backend.stop_guiding()

    def _on_started(self):
        self.guiding = "running"
        if self._polling_notice:
            self.say(f"Guiding at {self.exposure_s:.3f} s per frame. websocket-client is not installed, "
                     "so the data is read by HTTP polling (pip install websocket-client).", "ok")
        else:
            self.say(f"Guiding at {self.exposure_s:.3f} s per frame. "
                     "The graphs update at every loop iteration.", "ok")
        self._update_controls()

    def _on_stopped(self, warning):
        self.guiding = "idle"
        if warning:
            self.say("The display stopped listening, but the backend did not confirm the stop: " + warning, "error")
        else:
            self.say("Guiding stopped. The data stays on screen until you reset it.")
        self._update_controls()

    def _on_stream_event(self, kind, attempt):
        if kind == "retry":
            self.say(f"Data stream lost. Reconnecting, attempt {attempt} of {STREAM_MAX_RETRIES}...", "busy")
        elif kind == "restored":
            self.history.break_next = True
            self.say("Data stream restored. Guiding.", "ok")
        elif kind == "badmessage":
            self.say("The backend sent a message that is not valid JSON. It was ignored.", "error")
        elif kind == "polling":
            self._polling_notice = True
        elif kind == "failed":
            self.guiding = "idle"
            self.say("Data stream lost and not recovered. The mount may still be guiding: check the backend, "
                     "then press Connect.", "error")
            self._update_controls()

    def _on_status(self, answer):
        """Answer of GET /api/status: recover the state of a backend that is already running."""
        if self.source != "backend" or self.connecting or self.guiding != "idle":
            return
        if isinstance(answer.get("camera"), bool):
            self.camera = answer["camera"]
        if isinstance(answer.get("mount"), bool):
            self.mount = answer["mount"]
        if answer.get("guiding") is True:
            self.guiding = "starting"
            self.history.break_next = True
            self.say("The backend is already guiding. Showing its live data.", "ok")
            self.backend.start_guiding(attach_only=True)
        elif self.camera and self.mount:
            self.say("Camera and mount already connected. Ready to guide.", "ok")
        self._update_controls()

    def _on_message(self, message):
        """One loop iteration arrived."""
        if not isinstance(message, dict):
            return
        info = self.history.add(message)
        if info["target"]:
            self.target = info["target"]
        if isinstance(message.get("health"), dict):
            self._show_health(message["health"])
        if message.get("exposure_s") is not None:
            try:
                self.exposure_s = float(message["exposure_s"])
            except (TypeError, ValueError):
                pass
        fault = message.get("fault")
        if isinstance(fault, str) and fault:
            # The backend stopped the loop by itself: show why instead of staying on "Guiding".
            self.guiding = "idle"
            self.say(f"The backend loop stopped: {fault}", "error")
            self._update_controls()
        data = message.get("_image_bytes")
        if data is not None:
            array = decode_image(data) if data else None
            if array is not None:
                info.update(array=array, bytes=data)
                self.frame = info
            elif not self._image_error_shown:
                self._image_error_shown = True
                self.say(f"The image of iteration {info['iteration']} could not be decoded. "
                         '"image" must be a base64 JPEG or PNG.', "error")
        self._invalidate()

    HEALTH_TEXT = {"green": "Imaging OK", "orange": "Imaging degraded", "red": "Imaging fault"}

    def _show_health(self, health):
        """The traffic light the backend sends with every message ("health", outside the contract)."""
        level = str(health.get("level", "orange"))
        reasons = [str(reason) for reason in (health.get("reasons") or [])]
        self.health_lamp.set_kind({"green": "ok", "orange": "warn", "red": "error"}.get(level, "warn"))
        text = self.HEALTH_TEXT.get(level, "Imaging degraded")
        if reasons:
            text += ": " + reasons[0]
        self.health_text.setText(text)
        self.health_text.setToolTip("\n".join(reasons) if reasons else text)

    def _clear_health(self):
        self.health_lamp.set_kind("idle")
        self.health_text.setText("")
        self.health_text.setToolTip("")

    def reset_data(self, confirm=True):
        """Erase the graphs, the image and every iteration received."""
        if not len(self.history) and self.frame is None:
            self.say("Nothing to reset: no data has been received yet.")
            return
        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self, "Reset data",
                f"Erase the graphs, the image and the {len(self.history):,} recorded iterations?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No)
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self._clear_data()
        self.say("Graphs, image and data erased." + (" New data keeps coming in." if self.guiding == "running" else ""), "ok")

    def _clear_data(self):
        self.history.clear()
        self.frame, self.target = None, None
        self._field, self._image_error_shown, self._table_drawn = 12, False, 0.0
        self._shown_frame.clear()
        self._clear_health()
        self._invalidate()

    def save_image(self, overlay=False, path=None):
        """Save the last image: the exact bytes the backend sent, or the view with its overlay."""
        frame = self.frame
        if frame is None:
            self.say("No image to save yet.")
            return None
        stamp = datetime.fromtimestamp(frame["ts"]).strftime("%Y%m%d_%H%M%S")
        is_png = frame["bytes"].startswith(b"\x89PNG")
        extension = "png" if overlay or is_png else "jpg"
        name = f"startracker_frame_{frame['iteration']:06d}_{stamp}{'_overlay' if overlay else ''}.{extension}"
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save image", name, f"Image (*.{extension})")
            if not path:
                return None
        try:
            if overlay:
                was_checked = self.overlay_check.isChecked()
                self.overlay_check.setChecked(True)
                self._draw_image()
                exporter = pg.exporters.ImageExporter(self.image_plot.getPlotItem())
                exporter.parameters()["width"] = int(max(frame["array"].shape[1], 900))
                exporter.export(path)
                self.overlay_check.setChecked(was_checked)
            else:
                with open(path, "wb") as file:
                    file.write(frame["bytes"])
        except Exception as error:
            self.say(f"Could not save the image: {error}", "error")
            return None
        self.say(f"Image of iteration {frame['iteration']} saved to {path}", "ok")
        return path

    def export_csv(self, path=None):
        """Write every iteration in memory to a CSV file."""
        if not len(self.history):
            self.say("No data to export yet.")
            return None
        if path is None:
            name = "startracker_session_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", name, "CSV (*.csv)")
            if not path:
                return None
        columns = [("timestamp_unix_s", "ts")] + [(entry[1], entry[2]) for entry in self.TABLE_COLUMNS] + [
            ("predicted_error_x_px", "pex"), ("predicted_error_y_px", "pey")]
        try:
            with open(path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([name for name, _ in columns])
                data = self.history.data[:len(self.history)]
                for row in data:
                    cells = []
                    for _, field in columns:
                        value = float(row[COLUMN[field]])
                        cells.append("" if math.isnan(value) else str(int(value)) if field in ("i", "stars") else repr(value))
                    writer.writerow(cells)
        except OSError as error:
            self.say(f"Could not write the CSV file: {error}", "error")
            return None
        self.say(f"{len(self.history):,} iterations exported to {path}", "ok")
        return path

    def closeEvent(self, event):
        if self.backend is not None:
            self.backend.close()
        super().closeEvent(event)

    # ------------------------------------------------------------------ drawing
    def _invalidate(self, *args):
        self._dirty = True

    def _redraw_if_needed(self):
        if self._dirty:
            self._dirty = False
            self.redraw()

    def redraw(self):
        start, xmin, xmax = self.history.window(self.span)
        tab = self.tabs.currentIndex()
        if tab == 0:
            stats = self.history.stats(start)
            self._draw_numbers(stats)
            self._draw_guide_view()
            self._draw_scatter(start, stats)
            self._draw_charts(start, xmin, xmax)
            if self._hover is not None:
                self._draw_reading()
        elif tab == 1:
            self._draw_image()
        else:
            self._draw_table()

    def _draw_numbers(self, stats):
        history = self.history
        self.tiles["rms"].show_value(plain(stats["rms"]), f"X {plain(stats['rms_x'])} px, Y {plain(stats['rms_y'])} px")
        self.tiles["peak"].show_value(plain(stats["peak"]))
        if finite(stats["lstm"]) and finite(stats["naive"]) and stats["naive"] > 0:
            gain = round((1 - stats["lstm"] / stats["naive"]) * 100)
            note = f"{gain}% below naive" if gain > 0 else f"{-gain}% above naive" if gain < 0 else "same as naive"
            self.tiles["lstm"].show_value(plain(stats["lstm"]), note, "good" if gain > 0 else "bad" if gain < 0 else "flat")
            self.tiles["lstm"].setToolTip("The naive forecast assumes the error stays as it is.\n"
                                          f"Its error over the same frames: {plain(stats['naive'])} px RMS.")
        else:
            self.tiles["lstm"].show_value(plain(stats["lstm"]), "RMS, one frame ahead")
            self.tiles["lstm"].setToolTip("")
        self.tiles["loss"].show_value(smart(stats["loss"]))
        self.tiles["rate"].show_value("--" if not finite(stats["rate"]) else f"{stats['rate']:.{0 if stats['rate'] >= 10 else 1}f}",
                                      f"loop time {plain(stats['loop_ms'], 0)} ms")
        if len(history):
            self.tiles["frames"].show_value(f"{len(history):,}", clock(history.col("t")[-1]) + " elapsed")
        else:
            self.tiles["frames"].show_value("0", "since the last reset")

    def _latest_error(self):
        """(ex, ey, pex, pey) of the latest iteration that carries an error, or None."""
        history = self.history
        for index in range(len(history) - 1, max(-1, len(history) - 4), -1):
            row = history.data[index]
            if finite(row[COLUMN["ex"]]):
                return row[COLUMN["ex"]], row[COLUMN["ey"]], row[COLUMN["pex"]], row[COLUMN["pey"]]
        return None

    def _draw_guide_view(self):
        history, frame = self.history, self.frame
        tx, ty = self.target or (0.0, 0.0)
        if frame is not None and self._shown_frame.get("guide") is not frame:
            self.guide_image.setImage(frame["array"], autoLevels=False, levels=(0, 255))
            self._shown_frame["guide"] = frame
        self.guide_image.setVisible(frame is not None)

        # Zoom: out when the star leaves the view, in when it has settled.
        first = max(0, len(history) - TRAIL_LENGTH)
        trail_x, trail_y = history.col("ex", first), history.col("ey", first)
        reach = np.concatenate([np.abs(trail_x), np.abs(trail_y), np.abs(history.col("pex", first)), np.abs(history.col("pey", first))])
        reach = reach[np.isfinite(reach)]
        need = float(reach.max()) * 1.3 if reach.size else 0.0
        if need > self._field * 0.98 or need < self._field * 0.3:
            self._field = next((size for size in (6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
                                if size >= need * 1.2), 1024)
        half = self._field
        self.guide_plot.getViewBox().setRange(xRange=(tx - half, tx + half), yRange=(ty - half, ty + half), padding=0)
        self.guide_cross[0].setValue(tx)
        self.guide_cross[1].setValue(ty)

        seen = np.isfinite(trail_x)
        self.guide_trail.setData(x=tx + trail_x[seen][:-1], y=ty + trail_y[seen][:-1])
        latest = self._latest_error()
        if latest is None:
            for item in (self.guide_total, self.guide_leg_x, self.guide_leg_y):
                item.setData([], [])
            self.guide_star.setData([], [])
            self.guide_forecast.setData([], [])
        else:
            ex, ey, pex, pey = latest
            self.guide_leg_x.setData([tx, tx + ex], [ty, ty])
            self.guide_leg_y.setData([tx + ex, tx + ex], [ty, ty + ey])
            self.guide_total.setData([tx, tx + ex], [ty, ty + ey])
            self.guide_star.setData([tx + ex], [ty + ey])
            if finite(pex):
                self.guide_forecast.setData([tx + pex], [ty + pey])
            else:
                self.guide_forecast.setData([], [])
        if frame is None:
            self.guide_caption.setText("Waiting for the first frame. The crosshair marks the target.")
        else:
            count = len(frame["stars"])
            self.guide_caption.setText(f"Zoom on the target (crosshair), {2 * half} px across. "
                                       f"{count} star{'' if count == 1 else 's'} detected in the frame.")
        self.readouts["x"].setText(signed(latest[0]) + " px" if latest else "--")
        self.readouts["y"].setText(signed(latest[1]) + " px" if latest else "--")
        self.readouts["total"].setText(plain(math.hypot(latest[0], latest[1])) + " px" if latest else "--")
        self.readouts["forecast"].setText(f"{signed(latest[2])}, {signed(latest[3])} px" if latest and finite(latest[2]) else "--")

    def _draw_scatter(self, start, stats):
        history = self.history
        start = max(start, len(history) - 1500)
        ex, ey = history.col("ex", start), history.col("ey", start)
        seen = np.isfinite(ex)
        ex, ey = ex[seen], ey[seen]
        reach = float(np.hypot(ex, ey).max()) if ex.size else 0.0
        limit = nice_ceil(max(reach * 1.04, 0.5))
        self.scatter_plot.getViewBox().setRange(xRange=(-limit, limit), yRange=(-limit, limit), padding=0.04)
        self.scatter_dots.setData(x=ex, y=ey)
        if ex.size:
            self.scatter_latest.setData([ex[-1]], [ey[-1]])
        else:
            self.scatter_latest.setData([], [])
        radius = stats["rms"] if finite(stats["rms"]) else 0.0
        self.scatter_circle.setRect(-radius, -radius, 2 * radius, 2 * radius)
        self.scatter_circle.setVisible(radius > 0)

    def _draw_charts(self, start, xmin, xmax):
        history = self.history
        t = history.col("t", start)
        breaks = np.flatnonzero(history.col("gap", start) > 0)
        for chart in self.charts:
            plot, low, high = chart["plot"], math.inf, -math.inf
            for curve, name, field, colour in chart["curves"]:
                y = history.col(field, start)
                if chart["scale"] == "log":
                    y = np.where(y > 0, y, np.nan)
                curve.setData(*with_breaks(t, y, breaks))
                values = y[np.isfinite(y)]
                if values.size:
                    low, high = min(low, float(values.min())), max(high, float(values.max()))
            has_data = high >= low
            if chart["scale"] == "log":  # the view of a log plot works in powers of ten
                y0 = math.floor(math.log10(low) + 1e-9) if has_data else -3
                y1 = math.ceil(math.log10(high) - 1e-9) if has_data else 0
                y1 = max(y1, y0 + 1)
            elif chart["scale"] == "symmetric":
                y1 = nice_ceil(max(max(abs(low), abs(high)) * 1.08 if has_data else 0.0, chart["min_span"]))
                y0 = -y1
            else:
                y0, y1 = 0.0, nice_ceil(max(high * 1.08 if has_data else 0.0, chart["min_span"]))
            plot.setXRange(xmin, xmax, padding=0)
            plot.setYRange(y0, y1, padding=0.08)  # room for the labels of the lowest and highest ticks
            chart["note"].setVisible(not has_data)
            if not has_data:
                chart["note"].setText(chart["missing"] if len(history) else "No data yet. Connect, then start guiding.")
                chart["note"].setPos((xmin + xmax) / 2, (y0 + y1) / 2)

    # ---- reading line: the values under the mouse, on every time graph at once
    def _graphs_hovered(self, position):
        self._hover = position
        self._draw_reading()

    def _graphs_left(self):
        self._hover = None
        for chart in self.charts:
            chart["line"].hide()
        QtWidgets.QToolTip.hideText()

    def _draw_reading(self):
        history = self.history
        hovered = next((chart for chart in self.charts if chart["plot"].getViewBox().sceneBoundingRect().contains(self._hover)), None)
        if hovered is None or not len(history):
            for chart in self.charts:
                chart["line"].hide()
            QtWidgets.QToolTip.hideText()
            return
        t = history.col("t")
        wanted = hovered["plot"].getViewBox().mapSceneToView(self._hover).x()
        index = int(np.clip(np.searchsorted(t, wanted), 1, len(t) - 1)) if len(t) > 1 else 0
        if index > 0 and abs(t[index - 1] - wanted) <= abs(t[index] - wanted):
            index -= 1
        row = history.data[index]
        for chart in self.charts:
            chart["line"].setValue(row[COLUMN["t"]])
            chart["line"].show()
        lines = [f"{clock(row[COLUMN['t']])} elapsed, iteration {row[COLUMN['i']]:.0f}"]
        for curve, name, field, colour in hovered["curves"]:
            value = row[COLUMN[field]]
            lines.append(f"{name}: {smart(value, hovered['signed'])}" + (f" {hovered['unit']}" if finite(value) and hovered["unit"] else ""))
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "\n".join(lines), self.graphs)

    def _draw_image(self):
        frame = self.frame
        self.save_button.setEnabled(frame is not None)
        self.save_overlay_button.setEnabled(frame is not None)
        self.image_empty.setVisible(frame is None)
        self.image_item.setVisible(frame is not None)
        overlay = frame is not None and self.overlay_check.isChecked()
        for item in (self.image_stars, self.image_target, self.image_guide, self.image_text):
            item.setVisible(overlay)
        if frame is None:
            self.image_meta.setText("")
            return
        height, width = frame["array"].shape
        if self._shown_frame.get("image") is not frame:
            previous = self._shown_frame.get("image")
            self.image_item.setImage(frame["array"], autoLevels=False, levels=(0, 255))
            self._shown_frame["image"] = frame
            if previous is None or previous["array"].shape != frame["array"].shape:  # first frame or new size: show it all
                self.image_plot.getViewBox().setRange(xRange=(0, width), yRange=(0, height), padding=0.01)
        self.image_stars.setData(x=frame["stars"][:, 0], y=frame["stars"][:, 1])
        target, star = frame["target"], frame["star"]
        if target:
            self.image_target.setData([target[0]], [target[1]])
        else:
            self.image_target.setData([], [])
        if star:
            self.image_guide.setData([star[0]], [star[1]])
        else:
            self.image_guide.setData([], [])
        self.image_text.setVisible(overlay and star is not None)
        if star:
            error = f"   X {signed(frame['ex'])}   Y {signed(frame['ey'])} px" if finite(frame["ex"]) else ""
            self.image_text.setText("      Guide star" + error + " ")  # the leading spaces clear the square around the star
            self.image_text.setPos(star[0], star[1])
        count = len(frame["stars"])
        self.image_meta.setText(
            f"Iteration {frame['iteration']}, received at {datetime.fromtimestamp(frame['ts']).strftime('%H:%M:%S')}. "
            f"{width} x {height} px, {count} detected star{'' if count == 1 else 's'}.")

    def _draw_table(self):
        now = time.monotonic()
        if now - self._table_drawn < 1.0:  # at most one rebuild per second
            self._dirty = True
            return
        self._table_drawn = now
        history = self.history
        rows = min(len(history), TABLE_ROWS)
        self.table.setRowCount(rows)
        for r in range(rows):
            data = history.data[len(history) - 1 - r]  # newest first
            for c, (_, _, field, text) in enumerate(self.TABLE_COLUMNS):
                item = self.table.item(r, c)
                if item is None:
                    item = QtWidgets.QTableWidgetItem()
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(r, c, item)
                value = data[COLUMN[field]]
                item.setText("" if math.isnan(value) else text(value))
        self.csv_button.setEnabled(len(history) > 0)
        if len(history):
            listed = f"The {TABLE_ROWS} newest are listed, " if len(history) > TABLE_ROWS else "All are listed, "
            self.table_note.setText(f"{len(history):,} iteration{'' if len(history) == 1 else 's'} in memory. "
                                    + listed + "the CSV contains them all.")
        else:
            self.table_note.setText("No data yet. Connect, then start guiding.")


# =====================================================================================
# 7. Start
# =====================================================================================
def build_application():
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    application.setStyle("Fusion")
    palette = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    for role, colour in ((roles.Window, SKY), (roles.WindowText, INK), (roles.Base, PANEL), (roles.AlternateBase, RAISE),
                         (roles.Text, INK), (roles.Button, RAISE), (roles.ButtonText, INK), (roles.ToolTipBase, RAISE_2),
                         (roles.ToolTipText, INK), (roles.Highlight, RAISE_2), (roles.HighlightedText, INK),
                         (roles.PlaceholderText, INK_3)):
        palette.setColor(role, QtGui.QColor(colour))
    application.setPalette(palette)
    application.setStyleSheet(STYLE)
    return application


def main():
    parser = argparse.ArgumentParser(description="Star tracker guiding console")
    parser.add_argument("--backend", metavar="URL", nargs="?", const=API_BASE,
                        help=f"talk to the real backend (default address: {API_BASE}) instead of the demo")
    arguments = parser.parse_args()
    application = build_application()
    window = MainWindow(source="backend" if arguments.backend else DEFAULT_SOURCE, api_base=arguments.backend or API_BASE)
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
