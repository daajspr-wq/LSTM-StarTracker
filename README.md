# LSTM-StarTracker

Astronomical guiding application: it drives a mount and a camera to keep a sky object
still on the sensor, with an LSTM that predicts the drift of the field.

> Branch **`mainLSTM`**: the complete guiding pipeline (image → correction), the trained
> LSTM, the simulator used to train and test it, and the entry point for the frontend.

## Repository layout

| Folder | Content | Owner |
|---|---|---|
| [`devices/`](devices/README.md) | Mount and camera control (ASCOM Alpaca, Python) | hardware |
| [`src/guiding/preprocessing/`](src/guiding/preprocessing/) | Image calibration, star detection, star matching | preprocessing |
| [`src/guiding/lstm/`](src/guiding/lstm/README.md) | The LSTM: features, training, trained model, live guider; the simulator and the closed-loop test bench | LSTM + dataset |
| [`src/guiding/pipeline/`](src/guiding/pipeline/README.md) | **`GuidingPipeline`**: one call per frame, image in, correction + status out; **`backend.py`**, the server the frontend talks to; end-to-end test with simulated images | pipeline |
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

## Quick start

```bash
pip install -r requirements.txt           # numpy, scipy, torch, astropy, opencv-python, matplotlib, pytest
python -m pytest tests/ -q                # all tests
cd src/guiding/pipeline
python end_to_end.py --minutes 10         # whole chain on a simulated night, with images
uvicorn backend:app --port 8000           # backend for the frontend (simulated camera and mount)
python ../../../star_tracker_frontend.py --backend http://localhost:8000   # in a second terminal
```

Hardware layer: see [`devices/README.md`](devices/README.md) (ASCOM 7, `alpyca`).

## Status (simulation)

On 30 test nights never used in training, closed loop: LSTM 1.19 px RMS, proportional
controller 1.32 px, no correction 77.7 px (star lost on 22/30 nights). End-to-end with
images: 0.80 px RMS on a 10-minute test night. Details and limits:
[`src/guiding/lstm/RESULTS.md`](src/guiding/lstm/RESULTS.md).
Not yet tested on the sky.
