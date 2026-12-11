# LSTM-StarTracker

Astronomical guiding application: it drives a mount and a camera to keep a sky object
still on the sensor, with an LSTM that predicts the drift of the field.

## Repository layout

| Folder | Content | Owner |
|---|---|---|
| [`devices/`](devices/README.md) | Mount and camera control (ASCOM Alpaca, Python) | hardware |
| [`src/guiding/preprocessing/`](src/guiding/preprocessing/README.md) | Image calibration, star detection, star matching, FITS ingress (`frame_io`) | preprocessing |
| [`src/guiding/lstm/`](src/guiding/lstm/README.md) | The LSTM: features, training, trained model, live guider; the simulator and the closed-loop test bench | LSTM + dataset |
| [`src/guiding/pipeline/`](src/guiding/pipeline/README.md) | **`GuidingPipeline`**: one call per frame, image in, correction + status out; `frontend_adapter`; `backend.py`, the simulation server | pipeline |
| [`src/guiding/backend/`](src/guiding/backend/README.md) | **Hardware backend**: the same protocol served from the real camera (FITS, exposure time) — server, loop, image encoding, traffic light | imaging |
| `star_tracker_frontend.py` | The guiding console (desktop app); protocol in "Star tracker - backend to frontend interface.md" | frontend |
| `tests/` | Unit tests (`python -m pytest tests/ -q`) | all |

## Processing chain

```
camera ──► preprocessing (calibration, detection, matching vs frame 0) ──► pointing error (dx, dy) px
                                                                                  │
                                            LSTM (predicts the drift 2 s ahead) ◄─┘
                                                         │
                                                         ▼
                              correction (dx, dy) px ──► frontend (status) + mount (via devices/)
```

All of it, from the image to the correction, is `GuidingPipeline.step(image)` in
[`src/guiding/pipeline/guiding_pipeline.py`](src/guiding/pipeline/guiding_pipeline.py).
The model predicts where the field will be one latency + one frame ahead, so the
correction compensates the delay of the camera and the mount.

## Two backends, one protocol

Both speak the frontend contract and push the same JSON messages; they differ only in where
the images come from.

| Server | Images | Use |
|---|---|---|
| `src/guiding/pipeline/backend.py` | simulated night (`synth_nights` + the image model), closed loop against the simulated mount | demo and regression, no hardware |
| `src/guiding/backend/server.py` | real camera through `devices/` (FITS read by `frame_io`), exposure time chosen in the frontend | on the telescope |

## Quick start

```bash
pip install -r requirements.txt           # numpy, scipy, torch, astropy, opencv-python, matplotlib, pytest
python -m pytest tests/ -q                # all tests
cd src/guiding/pipeline
python end_to_end.py --minutes 10         # whole chain on a simulated night, with images
uvicorn backend:app --port 8000           # simulation backend (simulated camera and mount)
python ../../../star_tracker_frontend.py --backend http://localhost:8000   # in a second terminal
```

Real camera, with the exposure time chosen in the window:

```bash
pip install -r src/guiding/backend/requirements.txt
cd src/guiding/backend
python server.py                                    # camera through devices/ (ASCOM Alpaca)
STARTRACKER_CAMERA=simulated python server.py       # same server, simulated frames
```

Then `Connect`, set the exposure, `Start guiding`: the frontend calls
`POST /api/guiding/start?exposure=5.0`.

Hardware layer: see [`devices/README.md`](devices/README.md) (ASCOM 7, `alpyca`).

## Status (simulation)

On 30 test nights never used in training, closed loop: LSTM 1.19 px RMS, proportional
controller 1.32 px, no correction 77.7 px (star lost on 22/30 nights). End-to-end with
images: 0.80 px RMS on a 10-minute test night. Details and limits:
[`src/guiding/lstm/RESULTS.md`](src/guiding/lstm/RESULTS.md).
Not yet tested on the sky.
