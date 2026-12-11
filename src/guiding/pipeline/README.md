# Guiding pipeline

One call per camera frame: **image in, correction + status out**. This is the entry point
for the frontend and for the acquisition loop.

```python
import sys; sys.path.insert(0, "src/guiding/pipeline")   # from the repo root
from guiding_pipeline import GuidingPipeline

pipe = GuidingPipeline(worm_period_s=600)       # LSTM controller, trained model lstm/drift_lstm.pt
status = pipe.step(image)                       # image: 2-D numpy array (raw ADU), once per second
json_text = pipe.to_json(status)                # what the frontend receives
pipe.reset()                                    # new session: the next frame becomes the reference
```

Inside `step`: calibration (`preprocessing/preprocessing.py`, if master frames are given) →
`detect_stars` → `match_stars` against frame 0 → `OnlineGuider` (LSTM) → status.

## Files

| file | role |
|---|---|
| `guiding_pipeline.py` | `GuidingPipeline`, the entry point |
| `end_to_end.py` | the pipeline on a simulated night with images in the loop, scored against the truth |
| `image_model.py` | draws camera images from the simulator (Maxime's image model) |
| `render_night_images.py` | writes the images of one simulated night to disk (16-bit PNG + `truth.csv`) |
| `frontend_adapter.py` | status → the message `star_tracker_frontend.py` expects (interface document at the repo root) |
| `backend.py` | the HTTP + WebSocket server the frontend talks to; runs `GuidingPipeline` on a simulated camera and mount |
| `_paths.py` | puts `lstm/` and `preprocessing/` on the import path |

## Options

| argument | default | meaning |
|---|---|---|
| `controller` | `"lstm"` | `"lstm"`, `"lstm_adapt"` (experimental), `"p"` (proportional), `"none"` (measure only) |
| `ckpt` | `lstm/drift_lstm.pt` | trained model |
| `worm_period_s` | 600 | worm period of the mount (datasheet) |
| `latency` | 1 | frames between exposure and correction applied |
| `plate_scale` | 1.1 | arcsec / px, only for `error_arcsec` |
| `lost_px` | 200 | error beyond which the state becomes `lost` |
| `calibration` | `None` | `dict(dark=..., flat=..., bias=...)` master frames |
| `ref_rule` | `"robust"` | reference star rule, `"robust"` or `"repo"` (Maxime's) |

## Status: the contract with the frontend

`step()` returns a dict; `to_json()` the same as JSON (missing values are `null`).

| field | type | meaning |
|---|---|---|
| `frame` | int | frame number since the reference (0 = reference) |
| `t` | float, s | exposure time since the first frame |
| `state` | string | `reference`, `warming_up`, `guiding`, `no_measurement`, `lost` (below) |
| `message` | string | human-readable detail of the state, may be empty |
| `error_px` | [dx, dy] or null | pointing error vs the reference frame, pixels, sensor axes |
| `error_arcsec` | [dx, dy] or null | same in arcsec |
| `correction_px` | [dx, dy] | correction to send to the mount now, pixels, sensor axes (max 25 per axis) |
| `forecast_error_px` | [dx, dy] or null | LSTM forecast of the error that will be measured at the NEXT frame |
| `lstm_loss` | float or null | Huber loss (training units) of the forecast that targeted this frame: the live score of the model |
| `n_stars` | int | stars detected in this frame |
| `n_matched` | int | of which matched to the reference frame |
| `target` | {x, y} or null | where the reference star was in the reference frame (where it must stay) |
| `reference_star` | {x, y, fwhm} or null | where the reference star is now (for a crosshair) |
| `stars` | list of {x, y, fwhm, fwhm_a, fwhm_b, theta, amp, flux} | detections, brightest first (max 50) |
| `timing_ms` | {calibration, detection, matching, controller, total} | time spent per stage |

| state | when | correction |
|---|---|---|
| `reference` | first usable frame: it becomes the origin | 0 |
| `warming_up` | first ~60 s: the LSTM fills its window | 0 |
| `guiding` | normal operation | from the LSTM |
| `no_measurement` | frame not matched (clouds, too few stars) | from the LSTM if its window allows, else 0 |
| `lost` | error > `lost_px` | as computed; the operator should re-acquire (`reset()`) |

Example (line 300 of `status.jsonl` from `end_to_end.py --json`, `stars` shortened to one):

```json
{"frame": 300, "t": 299.983, "state": "guiding", "message": "",
 "error_px": [-0.535, 1.077], "error_arcsec": [-0.589, 1.185], "correction_px": [0.0, 0.286],
 "forecast_error_px": [-0.448, 0.881], "lstm_loss": 0.015,
 "n_stars": 28, "n_matched": 27,
 "target": {"x": 686.445, "y": 192.877}, "reference_star": {"x": 685.909, "y": 193.955, "fwhm": 3.255},
 "stars": [{"x": 484.944, "y": 127.743, "fwhm": 3.636, "fwhm_a": 3.671, "fwhm_b": 3.602, "theta": 93.402, "amp": 4150.43, "flux": 62178.816}],
 "timing_ms": {"calibration": 0.0, "detection": 534.41, "matching": 0.82, "controller": 1.32, "total": 536.55}}
```

The correction is in **pixels on the sensor axes**. Turning it into mount pulses (RA/Dec,
guide rate, camera angle) belongs to `devices/` and needs the camera-mount calibration:
not done yet.

## Testing without a camera

```bash
cd src/guiding/pipeline
python end_to_end.py --minutes 10 --json        # status.jsonl = a recorded frontend feed
python end_to_end.py --controller p             # compare with a proportional controller
python render_night_images.py --every 60 --pairs --preview
```

`end_to_end.py` simulates the camera and the mount; `GuidingPipeline` only sees images.
Every stage is scored against the true star positions (see `summary.txt`).

## Running with the frontend

```bash
pip install fastapi "uvicorn[standard]"                      # backend
pip install PySide6 pyqtgraph websocket-client               # frontend
cd src/guiding/pipeline
uvicorn backend:app --port 8000                              # terminal 1
python ../../../star_tracker_frontend.py --backend http://localhost:8000   # terminal 2
```

Press **Connect**, then **Start guiding**. The camera and the mount are simulated (a test
night of the dataset, one frame per second, images drawn with Maxime's model); everything
in between is the real pipeline: `detect_stars` → `match_stars` → LSTM → correction.
Environment variables: `SIM_NIGHT` (default 101), `SIM_SPEED` (1 = real time, 0 = as fast
as possible), `CONTROLLER` (`lstm`, `p`, `none`), `IMAGE_EVERY`, `IMAGE_SCALE`.

The routes and the message follow "Star tracker - backend to frontend interface.md".
How each field of the message is filled (`frontend_adapter.py`):

| frontend field | from the pipeline |
|---|---|
| `iteration`, `timestamp`, `loop_time_ms` | loop counter (+1 every message, 0 at each start), `time.time()`, measured duration |
| `image` | the frame as an 8-bit JPEG in base64, asinh-stretched for display |
| `stars` | all detections |
| `target` | position of the reference star in the reference frame |
| `error`, `guide_star` | `error_px`; `guide_star = target + error`. `null` when the frame is not measured |
| `prediction` | `target + forecast_error_px`: where the LSTM expects the star at the **next** iteration. The network forecasts 2 frames ahead (latency + 1); the 1-frame forecast is interpolated between now and that forecast |
| `command` | `correction_px` × plate scale, x → `ra`, y → `dec`: **sensor axes, not calibrated** (see below) |
| `lstm_loss` | `lstm_loss`: Huber loss of the forecast that targeted this frame. The model is pre-trained: there is no training step per iteration unless online adaptation is on |
| extra (ignored by the frontend) | `state`, `message`, `command_px`, `command_axes`, `n_matched`, and `fault` in the last message if the loop stops by itself |

Checked with the frontend itself: its `History` class parses our messages (test
`test_frontend_parses_our_messages`), and the window, run against `backend.py`, fills all
six graphs. On a simulated test night its own score of the LSTM forecast is 14 % below the
naive forecast ("the error will not change").

**Still to decide with the team** (also listed at the end of the interface document):
- `command` in RA/Dec arcsec needs the camera-mount calibration (camera angle, flip).
  `frontend_adapter.command_to_mount(..., camera_angle_deg, flip)` already does the rotation
  once the angle is known.
- the real camera and mount (devices/) are not plugged in yet: see the end of `backend.py`.
