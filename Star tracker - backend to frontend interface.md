# Star tracker - backend to frontend interface

Nov 27, 2026 · @Joseph DI NATALE

The frontend is the client: it sends a few HTTP requests to connect the hardware and to start or stop guiding, and it listens on one WebSocket where the backend pushes one JSON message per loop iteration. This page says what the backend must expose, what each message must contain, and how to check it against the real frontend.

It describes what `star_tracker_frontend.py` does today. Routes and field names are settings at the top of that file, so anything here can still change if the backend side needs it.

## In short

- The backend is an HTTP server. The frontend looks for it at `http://localhost:8000` by default. The address is a field in the window, so another port or another machine works too (then listen on `0.0.0.0`).
- Everything is JSON. No password, no token.
- Commands go from the frontend to the backend as HTTP requests: connect the hardware, start guiding, stop guiding.
- Live data goes from the backend to the frontend on one WebSocket, `/ws/guiding`: one text message per loop iteration. The frontend never writes on it.
- The frontend is a Python desktop program, not a web page, so the backend needs no CORS setup.
- A backend without WebSocket still works: the frontend can instead ask `GET /api/guiding/latest` four times per second.

## A session, call by call

&#91;embedded content: Call sequence of one guiding session, in four phases\]

Solid arrows are requests from the frontend, dashed arrows are the backend's answers, and the thick arrows are the loop messages pushed on the WebSocket.

## Routes

Six addresses, two of them optional. The POST requests arrive with an empty body: do not require JSON in the request.

| Route | When the frontend calls it | What it must answer | Answer within |
| --- | --- | --- | --- |
| `POST /api/connect` | Connect button | `{"camera": true, "mount": false}`, one boolean per device | 15 s |
| `POST /api/guiding/start` | Start guiding button, once the WebSocket is open | any 2xx, the body is ignored | 15 s |
| `POST /api/guiding/stop` | Stop guiding button | any 2xx, the body is ignored | 15 s |
| `WS /ws/guiding` | opened just before `start`, closed just after `stop` | accept the connection, then push one JSON message per loop iteration | 6 s to accept |
| `GET /api/status` (optional) | when the frontend opens, or when its backend address changes | `{"camera": true, "mount": true, "guiding": false}` | 3 s |
| `GET /api/guiding/latest` (optional) | every 250 ms while guiding, only if the frontend is set to polling | the latest loop message, or `null` before the first one | 5 s |

What each route has to respect:

- `connect` answers when both attempts are finished, with status 200 even if a device failed. A failed device is `false`, not an HTTP error: the frontend then tells the user which one to check. Only the JSON value `true` counts as connected.
- `start` answers at once and leaves the loop running in the background (a thread or an asyncio task). If it waits for the loop to end, the frontend gives up after 15 s.
- `start` and `stop` are safe to call twice. A second `start` while guiding must not launch a second loop.
- To refuse a request, answer 4xx or 5xx with `{"detail": "why"}`. The frontend shows that text, for example: `POST /api/guiding/start failed with status 409: camera or mount not connected.`
- The WebSocket accepts a connection even when the loop is not running, because the frontend connects before it asks to start.
- With `GET /api/status`, a frontend that is reopened finds the backend already connected, or already guiding. In that case it listens to the stream without calling `start`. Without this route it simply starts from "not connected".

## The message sent at every loop iteration

One JSON object per iteration, sent as one WebSocket text message when the iteration is finished. Every field is optional: a missing field only empties the graph that needs it. Fields the frontend does not know are ignored, so you can add your own.

```json
{
  "iteration": 128,
  "timestamp": 1794561780.52,
  "image": "<base64 JPEG or PNG>",
  "stars": [{"x": 512.4, "y": 88.1}, {"x": 321.3, "y": 239.1}],
  "guide_star": {"x": 321.3, "y": 239.1},
  "target": {"x": 320.0, "y": 240.0},
  "error": {"x": 1.3, "y": -0.9},
  "prediction": {"x": 321.1, "y": 239.3},
  "command": {"ra": -1.8, "dec": 1.1},
  "lstm_loss": 0.0123,
  "loop_time_ms": 248.0
}
```

| Field | Type and unit | What to put in it | If it is missing |
| --- | --- | --- | --- |
| `iteration` | integer | loop counter: +1 at every message, may restart at 0 at each start | the frontend counts the messages itself |
| `timestamp` | number, seconds | Unix time at the end of the iteration (`time.time()`) | the time of reception is used |
| `image` | string | the frame as a JPEG or PNG file, encoded in base64 | the previous image stays on screen |
| `stars` | list of `{"x", "y"}`, pixels | every star detected in the frame | no circles on the image, no star count |
| `guide_star` | `{"x", "y"}`, pixels | measured centroid of the tracked star | no marker on the image |
| `target` | `{"x", "y"}`, pixels | where that star must stay | deduced from `guide_star` and `error` when both are sent |
| `error` | `{"x", "y"}`, pixels | `guide_star` minus `target` | computed from `guide_star` and `target` |
| `prediction` | `{"x", "y"}`, pixels | LSTM forecast of where `guide_star` will be at the next iteration | no forecast marker, no LSTM forecast error |
| `command` | `{"ra", "dec"}`, arcsec | correction sent to the mount during this iteration | the mount corrections graph stays empty |
| `lstm_loss` | number above 0 | loss of this iteration's training step | the loss graph stays empty |
| `loop_time_ms` | number, milliseconds | duration of this iteration | computed from the timestamps |

Accepted instead of the fields above: `predicted_error` (the forecast relative to `target`) for `prediction`, `image_url` (a path or URL that the frontend downloads) for `image`, and `star_count` (a number) for `stars`.

How the LSTM is judged: the frontend compares the `prediction` received at iteration k with the `guide_star` measured at iteration k+1. It does the same for a naive forecast (the error does not change) and shows whether the LSTM beats it. So `prediction` must be the forecast for the next iteration, and `iteration` must go up by exactly 1: a skipped number is not scored.

## Rules for the values

### Image

- Send the encoded file (the bytes of a JPEG or a PNG) in base64, not the raw pixel array. With OpenCV: `base64.b64encode(cv2.imencode(".jpg", frame)[1].tobytes()).decode()`.
- Send 8 bits per pixel, already stretched for display. The frontend shows grey levels 0 to 255 as they are and applies no contrast. A 12-bit frame saved as a 16-bit PNG comes out almost black: its brightest star lands at level 16 out of 255.
- Any size works, and colour is shown in grey. Every coordinate in the message is in pixels of the image as sent: if you shrink the frame before sending, scale the coordinates the same way.
- The image can be left out of some messages (one in five, for example) to save time. The frontend keeps the previous one.
- Checked on one machine: 1936 x 1096 JPEG frames, 540 kB per message, 3 messages per second for 50 s, none lost.

### Coordinates

- Pixels, origin at the top left corner of the image, x to the right, y down.
- Whole values are pixel centres, as in numpy and OpenCV (`frame[y, x]`). Centroids are expected as decimals.
- `stars`, `guide_star`, `target`, `prediction` and `error` all use this same frame.

### Numbers

- Plain JSON numbers. A number sent as a string (`"1.3"`) is read as missing.
- Convert numpy values first: `float(value)`, `int(value)`, `array.tolist()`. `json.dumps` raises a `TypeError` on a `numpy.float32` or a `numpy.int64`.
- Never send `NaN` or `Infinity`. Leave the field out or send `null`: both are read as missing.

## When things go wrong

| Situation | What the backend should do | What the frontend does |
| --- | --- | --- |
| A device does not connect | answer 200 with `false` for that device | names the device and keeps Start guiding disabled until a Connect succeeds |
| The guide star is lost for an iteration | still send the message, with `guide_star` and `error` left out or `null` | the curves show a gap, the image keeps updating |
| The WebSocket closes while guiding | keep the loop running and accept the new connection | reconnects every 2 s, 5 attempts, then tells the user the stream is lost |
| The frontend is closed while guiding | keep guiding, and drop the dead connection without stopping the loop | when reopened, reads `/api/status` and listens again |
| `start` arrives while already guiding | answer 2xx and keep the single loop | carries on |
| The loop stops by itself (camera unplugged, exception) | not defined yet, see the last section | receives nothing more and keeps showing "Guiding" |

A message that is not valid JSON is ignored with a warning. The messages that follow are still read.

## A minimal backend to start from

`backend.py` below already speaks this protocol: it was run against the real frontend, and all six graphs fill in. It is a FastAPI skeleton with placeholder values. Put the real work in `one_iteration`. The `image` line is commented out until you have a frame to send.

```python
"""Minimal backend that speaks the frontend's protocol.

Install:  pip install fastapi "uvicorn[standard]"
Run:      uvicorn backend:app --port 8000
Then:     python star_tracker_frontend.py --backend http://localhost:8000
"""
import asyncio
import math
import time

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

app = FastAPI()
state = {"camera": False, "mount": False, "guiding": False}
clients = set()    # frontends listening on the WebSocket
latest = None      # last loop message, for GET /api/guiding/latest
loop_task = None


@app.post("/api/connect")
async def connect():
    state["camera"] = True   # TODO: open the camera, True only if it answered
    state["mount"] = True    # TODO: open the mount, True only if it answered
    return {"camera": state["camera"], "mount": state["mount"]}


@app.get("/api/status")
async def status():
    return state


@app.post("/api/guiding/start")
async def start():
    global loop_task
    if not (state["camera"] and state["mount"]):
        raise HTTPException(status_code=409, detail="camera or mount not connected")
    state["guiding"] = True
    if loop_task is None or loop_task.done():
        loop_task = asyncio.create_task(guiding_loop())   # runs in the background: the answer leaves at once
    return {"guiding": True}


@app.post("/api/guiding/stop")
async def stop():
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
        while True:   # the frontend never sends anything: this only waits for it to leave
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.discard(websocket)


def one_iteration(iteration):
    """One pass of the guiding loop. Blocking code is fine here: it runs in a worker thread."""
    began = time.time()
    # TODO: read the image, detect the stars, preprocess, compute the error,
    #       train the LSTM, command the mount. The values below are placeholders.
    time.sleep(0.25)
    target = {"x": 320.0, "y": 240.0}
    error = {"x": 2.0 * math.sin(iteration / 10), "y": 1.0 * math.cos(iteration / 14)}
    star = {"x": target["x"] + error["x"], "y": target["y"] + error["y"]}
    return {
        "iteration": iteration,
        "timestamp": time.time(),
        # "image": base64.b64encode(cv2.imencode(".jpg", frame)[1].tobytes()).decode(),
        "stars": [star],
        "guide_star": star,
        "target": target,
        "error": error,
        "prediction": star,   # TODO: the LSTM forecast for the next iteration
        "command": {"ra": -1.5 * error["x"], "dec": -1.5 * error["y"]},
        "lstm_loss": 0.01 + math.exp(-iteration / 50),
        "loop_time_ms": (time.time() - began) * 1000,
    }


async def guiding_loop():
    global latest
    iteration = 0
    while state["guiding"]:
        latest = await asyncio.to_thread(one_iteration, iteration)
        for websocket in list(clients):
            try:
                await websocket.send_json(latest)
            except Exception:
                clients.discard(websocket)
        iteration += 1
```

To check your own backend:

1. Start it: `pip install fastapi "uvicorn[standard]"`, then `uvicorn backend:app --port 8000`.
2. Start the frontend on it: `pip install PySide6 pyqtgraph numpy websocket-client`, then `python star_tracker_frontend.py --backend http://localhost:8000`. Press Connect, then Start guiding.
3. Read the graphs: one that stays empty names the field it is waiting for.

Started with no argument, the frontend runs in demo mode and shows a complete session with simulated data. The routes can also be tried by hand:

```bash
curl -X POST http://localhost:8000/api/connect
curl -X POST http://localhost:8000/api/guiding/start
curl http://localhost:8000/api/guiding/latest
curl -X POST http://localhost:8000/api/guiding/stop
```

## Still to decide

- [ ] Calibration: the frontend has a single Start guiding button. Does the backend need a separate calibration step before guiding?
- [ ] Loop failure: nothing tells the frontend that the loop stopped by itself. One option is a last message carrying a `fault` text, which the frontend would show in its status line. This is not implemented yet.
- [ ] Settings: the frontend sends no parameter (exposure time, gain, choice of the guide star). Should it?
- [ ] Mount corrections: the frontend labels `command` in arcsec, with the keys `ra` and `dec`. Say so if the mount works with another unit or other axes.
