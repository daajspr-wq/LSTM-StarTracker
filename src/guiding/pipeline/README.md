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
| `n_stars` | int | stars detected in this frame |
| `n_matched` | int | of which matched to the reference frame |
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
{"frame": 300, "t": 299.98, "state": "guiding", "message": "",
 "error_px": [-0.54, 1.08], "error_arcsec": [-0.59, 1.19], "correction_px": [0.0, 0.29],
 "n_stars": 28, "n_matched": 27, "reference_star": {"x": 685.91, "y": 193.95, "fwhm": 3.26},
 "stars": [{"x": 484.94, "y": 127.74, "fwhm": 3.64, "fwhm_a": 3.67, "fwhm_b": 3.6, "theta": 93.4, "amp": 4150.43, "flux": 62178.82}],
 "timing_ms": {"calibration": 0.0, "detection": 512.66, "matching": 0.75, "controller": 1.15, "total": 514.56}}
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
