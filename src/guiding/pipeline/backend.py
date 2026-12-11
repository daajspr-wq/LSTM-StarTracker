"""
backend.py - The backend server star_tracker_frontend.py talks to.

Protocol: "Star tracker - backend to frontend interface.md" (repo root), routes unchanged:
    POST /api/connect          -> {"camera": bool, "mount": bool}
    GET  /api/status           -> {"camera": bool, "mount": bool, "guiding": bool}
    POST /api/guiding/start    -> starts the loop in the background (safe to call twice)
    POST /api/guiding/stop     -> stops it (safe to call twice)
    GET  /api/guiding/latest   -> last loop message, or null
    WS   /ws/guiding           -> one JSON message per loop iteration (frontend_adapter.py)

Every iteration: image -> GuidingPipeline.step() -> correction to the mount -> message.

Camera and mount: SIMULATED for now. The camera is a simulated night of the dataset (same
physics as training: polar misalignment, periodic error, seeing, backlash; images drawn with
Maxime's model) and the mount receives the corrections, so the guiding loop is real and
closed. Plugging the real devices (devices/startracker_devices) means replacing
SimulatedSession by a class with the same two methods, see the end of this file.

Run, from this folder:
    pip install fastapi "uvicorn[standard]"
    uvicorn backend:app --port 8000
then, from the repo root:
    python star_tracker_frontend.py --backend http://localhost:8000
and press Connect, then Start guiding.

Settings (environment variables, all optional):
    SIM_SEED=0  SIM_NIGHT=101   which simulated night (101 = a test night never used in training)
    SIM_SPEED=1.0               1 = real time (one frame per second); 0 = as fast as possible
    CONTROLLER=lstm             lstm | lstm_adapt | p | none
    IMAGE_EVERY=1               send the image every N messages (0 = never)
    IMAGE_SCALE=1.0             shrink the image before sending (coordinates follow)
"""
import asyncio
import os
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

import _paths  # noqa: F401
from frontend_adapter import to_frontend
from guiding_pipeline import GuidingPipeline
from image_model import FrameRecorder, NightCamera
from synth_nights import make_night, sample_params

CFG = {
    "seed": int(os.environ.get("SIM_SEED", 0)),
    "night": int(os.environ.get("SIM_NIGHT", 101)),
    "speed": float(os.environ.get("SIM_SPEED", 1.0)),
    "controller": os.environ.get("CONTROLLER", "lstm"),
    "image_every": int(os.environ.get("IMAGE_EVERY", 1)),
    "image_scale": float(os.environ.get("IMAGE_SCALE", 1.0)),
}
OPTS = dict(max_shift_px=25.0, lost_px=200.0, plate_scale=1.1, max_misalign_deg=1.0,
            wind=False, stars=True, stars_mean=18.0, stars_sigma=5.0, latency=1,
            ref_frac=0.5, ref_spread=3.0)


class Stop(Exception):
    pass


class SimulatedSession:
    """Simulated camera + mount around a real GuidingPipeline, run in a worker thread.

    The simulator calls on_frame() when an exposure is taken (we draw the image) and
    step() when that frame reaches the backend (we run the pipeline and return the
    correction to the simulated mount). publish(message) is called once per iteration."""

    def __init__(self, publish, stop_event):
        self.publish, self.stop_event = publish, stop_event
        p = sample_params(np.random.default_rng([CFG["seed"], CFG["night"]]), None, 3.0,
                          OPTS["max_shift_px"], OPTS["lost_px"], OPTS["plate_scale"],
                          OPTS["max_misalign_deg"], OPTS["wind"])
        self.pipe = GuidingPipeline(controller=CFG["controller"],
                                    worm_period_s=p["worm_period_est_s"],
                                    latency=OPTS["latency"], plate_scale=OPTS["plate_scale"],
                                    lost_px=OPTS["lost_px"], max_stars_in_status=200)
        self.rec = FrameRecorder(frames=None)
        self.cam = None
        self.images = {}
        self.iteration = 0
        self.t_last = None

    def run(self):
        make_night(CFG["seed"], CFG["night"], OPTS, guider=self, on_frame=self.on_frame)

    def on_frame(self, i, t, stars, truth, e_true):
        if self.stop_event.is_set():
            raise Stop()
        self.rec(i, t, stars, truth, e_true)
        if self.cam is None:
            self.cam = NightCamera(self.rec, n_stars=len(truth["xy"]), seed=CFG["night"])
        self.images[float(t)] = self.cam.render(i)
        del self.rec.rec[i]

    def step(self, m):
        began = time.perf_counter()
        img = self.images.pop(float(m.t))
        status = self.pipe.step(img, t=m.t)
        msg = to_frontend(status, self.iteration, image=img, image_every=CFG["image_every"],
                          image_scale=CFG["image_scale"], plate_scale=OPTS["plate_scale"],
                          loop_time_ms=1000 * (time.perf_counter() - began))
        self.iteration += 1
        self.publish(msg)
        if CFG["speed"] > 0:                       # pace: one frame per 1/speed seconds
            now = time.monotonic()
            if self.t_last is not None:
                time.sleep(max(0.0, 1.0 / CFG["speed"] - (now - self.t_last)))
            self.t_last = time.monotonic()
        return tuple(status["correction_px"])


# ======================================================================================
# HTTP / WebSocket server
# ======================================================================================
app = FastAPI(title="LSTM-StarTracker backend")
state = {"camera": False, "mount": False, "guiding": False}
clients = set()
latest = None
worker = None
stop_event = threading.Event()
main_loop = None


async def _broadcast(msg):
    global latest
    latest = msg
    for ws in list(clients):
        try:
            await ws.send_json(msg)
        except Exception:
            clients.discard(ws)


def _publish_from_thread(msg):
    asyncio.run_coroutine_threadsafe(_broadcast(msg), main_loop)


def _run_session():
    fault = None
    try:
        SimulatedSession(_publish_from_thread, stop_event).run()
        if not stop_event.is_set():
            fault = "the simulated night is over"
    except Stop:
        pass
    except Exception as exc:                      # report instead of dying silently
        fault = f"guiding loop stopped: {type(exc).__name__}: {exc}"
    state["guiding"] = False
    if fault:                                     # proposed 'fault' field (interface doc, last section)
        _publish_from_thread(dict(latest or {}, fault=fault, image=None))


@app.post("/api/connect")
async def connect():
    state["camera"] = True     # simulated devices: always available
    state["mount"] = True
    return {"camera": state["camera"], "mount": state["mount"]}


@app.get("/api/status")
async def status():
    return state


@app.post("/api/guiding/start")
async def start():
    global worker, main_loop
    if not (state["camera"] and state["mount"]):
        raise HTTPException(status_code=409, detail="camera or mount not connected")
    if worker is not None and worker.is_alive() and stop_event.is_set():
        await asyncio.to_thread(worker.join, 5.0)  # a stop is still finishing
    if worker is not None and worker.is_alive():
        return {"guiding": True}                  # already running: keep the single loop
    main_loop = asyncio.get_running_loop()
    stop_event.clear()
    state["guiding"] = True
    worker = threading.Thread(target=_run_session, daemon=True)
    worker.start()
    return {"guiding": True}


@app.post("/api/guiding/stop")
async def stop():
    stop_event.set()
    state["guiding"] = False
    return {"guiding": False}


@app.get("/api/guiding/latest")
async def get_latest():
    return latest


@app.websocket("/ws/guiding")
async def stream(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        while True:                               # the frontend never writes: wait for it to leave
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.discard(websocket)

# --------------------------------------------------------------------------------------
# Real hardware (not done yet). A RealSession needs the same shape as SimulatedSession:
#   loop: image = camera.expose(1 s) -> status = pipe.step(image)
#         -> mount.pulse(status["correction_px"] converted to RA/Dec with the calibration)
#         -> publish(to_frontend(status, iteration, image=image))
# with the camera and mount of devices/startracker_devices, and connect() returning
# whether each device really answered.
# --------------------------------------------------------------------------------------
