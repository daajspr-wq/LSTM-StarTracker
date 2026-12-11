# Results - LSTM guider (December 10, 2026)

Dataset: 300 synthetic nights (`python synth_nights.py --nights 300 --seed 0 --stars`), split by
whole night 240 / 30 / 30. All numbers in **pixels** (1.1 arcsec/px). Test nights were never
used for training or for choosing anything.

Model: `DriftLSTM` (model.py) (1 LSTM layer, hidden 32, 6,626 parameters), Huber loss,
inputs from `features.FeatureState`, checkpoint `drift_lstm.pt`.

## 1. Prediction (open loop), 30 test nights

Error between the predicted position and the TRUE position of the star, latency + 1 s ahead:

| predictor | RMS px |
|---|---|
| window mean (no prediction) | 6.19 |
| last position | 1.72 |
| linear regression | 1.40 |
| **LSTM** | **1.14** |

## 2. Guiding (closed loop), 30 test nights

The controller drives the simulated mount; score = RMS of the TRUE error left on the star
after the first minute. "lost" = star drifted beyond 200 px.

| conditions | no correction | P controller | **LSTM** | LSTM + online adaptation |
|---|---|---|---|---|
| normal | 77.7 (22/30 lost) | 1.32 (median 0.79) | **1.19** (median 0.82) | - |
| wind gusts (never seen in training) | - | 1.48 | **1.32** | 1.29 |
| true latency 2 s, guider assumes 1 s | - | 1.32 | **1.27** | do not use (see below) |
| few stars (8 on average) | - | **1.89** | 2.02 | - |

No night was lost by the P controller or the LSTM in any condition.

## 3. What was tried and what it showed

- **Shared feature code.** Training and live guiding now build the inputs with the same
  causal function. The closed-loop error (1.19 px) is therefore close to the open-loop one
  (1.14 px): there is no hidden gap between training and use.
- **Few stars.** First version: 4.17 px (P: 1.89). Cause: the guider needed 30 measured
  frames out of the last 60; with ~3 matched stars half the frames fail, and the guider fell
  silent for minutes. Lowered to 10 (`features.MIN_VALID`), retrained: 2.02 px.
  Still slightly worse than P in this condition.
- **Retraining on nights flown by the LSTM itself** (`dagger.py`, 3 iterations, 120 nights
  each, ~100k windows per iteration): closed-loop validation 1.08 → 1.13 / 1.11 / 1.11 px.
  No gain, the first model was kept. The distribution shift between the data policy and the
  LSTM is small because the inputs are relative to the window and normalised.
- **Online adaptation** (`online_guider.py`, `adapt=True`): a few gradient steps every 60 s on
  the current night. No gain in normal conditions, small gain with wind (1.32 → 1.29 px,
  median 0.94 → 0.88). With a wrong latency it was harmful (5.99 px with the first model),
  because its training targets are built with the assumed latency. **Off by default**;
  worth testing again on real nights, where the simulator/reality gap is what it is for.

## 4. End-to-end test with images (`pipeline/end_to_end.py`)

Test night 101 (polar misalignment 0.64°, periodic error 35" p-p, average seeing), 10 min:
image (1280x960) → `GuidingPipeline`: `detect_stars` → `match_stars` (vs frame 0) → LSTM → simulated mount.

| | value |
|---|---|
| guiding error after the first minute | RMS 0.80 px, p95 1.57 px |
| preprocessing: measured offset vs true star shift | median 0.16 px, p95 0.31 px |
| valid measurements | 99.8 % |
| time per frame | detection 520 ms, matching 0.6 ms, LSTM 1.6 ms |

Detection (one Gaussian fit per star) is the only stage that matters for the 1 Hz budget.

## 5. Limits

All of this is in simulation. Its validity on the sky depends on how close the simulator is
to the real mount and seeing (most uncertain: the seeing common fraction, the periodic error
shape, backlash). Next step: record a real night guided by P, and check the LSTM's
predictions on it before letting it drive the mount.
