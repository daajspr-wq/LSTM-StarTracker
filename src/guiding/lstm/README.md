# LSTM drift model

Predicts where the star field will be `latency + 1` seconds ahead, so that the correction
sent now lands when the field gets there. Results and limits: [`RESULTS.md`](RESULTS.md).

## Files

| file | role |
|---|---|
| **The model** | |
| `model.py` | `DriftLSTM`: 60 s x 9 features → (dx, dy), 1 LSTM layer, hidden 32, 6,626 parameters |
| `drift_lstm.pt` | **the trained model** (versioned: see the `!` rule in `.gitignore`) |
| `features.py` | builds the 9 inputs and the target, frame by frame; the ONLY place where it is done |
| `online_guider.py` | `OnlineGuider`: the trained LSTM as a live controller, one `step` per second |
| `interfaces.py` | shared constants (`FEATURES`, `WINDOW = 60`, `MAX_SHIFT_PX = 25`, dead band) and `clamp_correction` |
| **Training** | |
| `dataset.py` | synthetic nights → training windows (through `features.py`), metrics in px |
| `train.py` | training with early stopping on the validation RMS in pixels → `drift_lstm.pt` |
| `dagger.py` | retraining on nights flown by the LSTM itself (tried: no gain, see RESULTS.md) |
| **Simulator and test bench** | |
| `synth_nights.py` | synthetic nights: polar misalignment, worm periodic error, seeing, backlash, field rotation |
| `star_field.py` | the star field seen by the camera (positions, flux, missed and false detections) |
| `reference_frame.py` | `ReferenceFrame`: offset of a star list with respect to frame 0 |
| `closed_loop_eval.py` | replays a night with a controller in the loop; `PGuider` (proportional) and `NullGuider` |
| `evaluate.py` | closed-loop score of the LSTM vs P vs no correction, with robustness options |
| `audit_dataset.py` | 16 checks on a generated dataset |

## Inputs (9 per second, 60 s window)

`ol_x, ol_y` open-loop position relative to the window mean · `u_x, u_y` correction applied ·
`dt` · `worm_sin, worm_cos` worm phase · `sat` saturated star · `valid` frame measured.
Positions and corrections are divided by a causal robust scale and soft-clipped.
Target: `(ol[j + latency + 1] − window mean) / scale`. Units: pixels, sensor axes.

The correction sent is `window mean + prediction × scale − corrections already sent`,
clamped to 25 px per axis with a 0.15 px dead band.

## Usage

Flat imports: run from this folder.

```bash
cd src/guiding/lstm
python synth_nights.py --nights 300 --seed 0 --stars --out data/synth   # ~10 min, ~140 MB (git-ignored)
python audit_dataset.py data/synth
python train.py --data data/synth                 # ~5 min on a laptop CPU -> drift_lstm.pt
python evaluate.py --ckpt drift_lstm.pt           # closed loop on the 30 test nights (~10 min)
python evaluate.py --wind --kinds p,lstm          # robustness: wind, --latency 2 --guider-latency 1, --stars-mean 8
```

As a controller:

```python
from online_guider import OnlineGuider
g = OnlineGuider("drift_lstm.pt", worm_period_s=600)
dx, dy = g.step_offset(t, (ex, ey))     # error (px) vs frame 0, or None if not measured
```

`synth_nights.make_windows` / `adaptive_scale` are kept only for `audit_dataset.py`;
training uses `features.py`, the same code as the live guider.
