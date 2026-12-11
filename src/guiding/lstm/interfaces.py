"""
interfaces.py - The contract between the data side and the network side.

THERE IS NO LOGIC IN HERE. Only names, units, shapes and constants.
Nothing in this file "runs": it exists so that the two halves of the code fit together.

Both halves import from here. Whoever changes something tells the other immediately.

The points marked TO DECIDE must be closed together, today, before any more code.
"""
from dataclasses import dataclass, field
from typing import Protocol

SIDEREAL_ARCSEC_PER_S = 15.041


# ======================================================================================
# 1. What Maxime sends us, once per second
# ======================================================================================
@dataclass
class Star:
    """One star as the preprocessing stage reports it."""
    x: float          # absolute position on the sensor, pixels
    y: float
    fwhm: float       # full width at half maximum, pixels: a direct seeing measure
    fwhm_a: float     # major axis of the fitted ellipse
    fwhm_b: float     # minor axis
    theta: float      # orientation of the ellipse, degrees
    amp: float        # peak brightness, digital units: tells us about saturation
    flux: float       # total brightness: the optimal weight in the average


@dataclass
class Measurement:
    """One frame. TO DECIDE with Maxime: the timestamp is missing from his current
    dictionary. We need the START OF EXPOSURE, not the end of processing."""
    t: float                      # seconds, monotonic, start of exposure
    stars: list[Star] = field(default_factory=list)


@dataclass
class CameraCalibration:
    """Needed only if step() must return mount commands rather than pixels.
    TO DECIDE: who owns this conversion, us or whoever drives the mount."""
    plate_scale: float    # arcsec per pixel
    rotation_rad: float   # camera rotation with respect to the mount axes
    flip: bool            # True if the sensor is mirrored


# ======================================================================================
# 2. The window that goes into the network
# ======================================================================================
# The order of this list IS the order of the columns. Do not change it silently.
# EVERYTHING here is in PIXELS on the sensor axes x and y, never arcsec on RA/Dec:
# that is what the preprocessing delivers, what the safety cap is set in, and what the
# corrections are expressed in.
FEATURES = [
    "ol_x",         # open-loop position x, relative to the window mean, normalised
    "ol_y",         # same for y
    "u_x",          # correction applied at that frame, x, normalised
    "u_y",          # same for y
    "dt",           # seconds since the previous frame, about 1
    "worm_sin",     # phase of the worm gear
    "worm_cos",
    "sat",          # 1 if the frame was saturated
    "valid",        # 0 if the frame was lost
    # TO DECIDE: these three come free from reference_frame and look worth having
    # "fwhm",         # instantaneous seeing
    # "scatter",      # disagreement between stars: measurement quality
    # "n_matched",    # how many stars backed this measurement
]

WINDOW = 60                     # how many seconds of history the network reads
INPUT_SIZE = len(FEATURES)      # number of columns: used in the model and in the generator
OUTPUT_SIZE = 2                 # RA, Dec

LATENCY_K = 1                   # TO MEASURE: frames between exposure and executed correction
HORIZON = LATENCY_K + 1         # how many frames ahead the network predicts


# ======================================================================================
# 3. What the network predicts
# ======================================================================================
# TARGET: the open-loop position at instant (j + HORIZON),
#         minus the mean of the valid positions in the window,
#         divided by the night's noise scale.
#
# CORRECTION: window_mean + prediction * scale - sum of corrections already sent,
#             then dead band and limit.
#
# Both formulas are written here once, so the data generator and the guider cannot
# interpret them in two different ways.


# ======================================================================================
# 4. Start-up behaviour
# ======================================================================================
# Frame 0        defines the reference. It is not a measurement: it does not enter
#                the buffer, and no target comes from it.
# Frames 1..59   the buffer fills. No prediction is possible, step() returns (0, 0).
# Frame 60       first full window: first prediction, first correction sent.
# Frame 61+K     the first prediction can be compared with reality: weight updates start.
#
# Those first 60 seconds are an open-loop stretch that comes for free, with no special
# phase: it is enough to estimate the night's noise scale. It is NOT enough to learn the
# periodic error, whose cycle lasts 4 to 15 minutes; that must come from pre-training and
# from the online updates that continue all night.


# ======================================================================================
# 5. Safety
# ======================================================================================
# The cap on one second of correction is NOT a physical ceiling of the mount: with rate
# commands the mount can move much further than one guide pulse would suggest. It is a
# limit WE impose, so that a single bad prediction cannot ruin the exposure.
# It is expressed in sensor pixels, which makes it independent of the camera scale.
MAX_SHIFT_PX = 25.0             # confirmed with Maxime: max correction per second
CLAMP_PER_AXIS = True           # TO DECIDE: True = 25 px on each axis (35 px diagonally)
                                #            False = 25 px on the magnitude of the vector
LOST_PX = 200.0                 # TO DECIDE: beyond this drift the star counts as lost

PLATE_SCALE = 2.0               # TO CONFIRM with Maxime: arcsec per pixel.
                                # Only needed to report results in arcsec; the loop itself
                                # never uses it.
DEADBAND_PX = 0.15              # below this, send nothing: do not chase the seeing
MAX_LOST_FRAMES = 5             # how many starless frames before we stop correcting
GRAD_CLIP_NORM = 1.0


def clamp_correction(dx: float, dy: float, max_shift_px: float = MAX_SHIFT_PX,
                     deadband_px: float = DEADBAND_PX,
                     per_axis: bool = CLAMP_PER_AXIS) -> tuple[float, float]:
    """Correction in sensor pixels (x, y) in, clamped correction out.

    The one piece of logic in this file, because it MUST be identical on both sides. The
    simulator imports this very function, so the network cannot be trained against an
    actuator that behaves differently from the real one. Having written it twice is
    exactly how that mismatch happens, and nothing would report it.

    Dead band is applied PER AXIS: a correction of (0.05, 8.0) keeps its y component.
    """
    import math
    dx = 0.0 if abs(dx) < deadband_px else dx
    dy = 0.0 if abs(dy) < deadband_px else dy
    if per_axis:
        lo, hi = -max_shift_px, max_shift_px
        return min(max(dx, lo), hi), min(max(dy, lo), hi)
    norm = math.hypot(dx, dy)
    if norm <= max_shift_px or norm == 0.0:
        return dx, dy
    k = max_shift_px / norm
    return dx * k, dy * k


# ======================================================================================
# 6. The two signatures where the two halves meet
# ======================================================================================
class Guider(Protocol):
    """What the network side delivers and the data side tests.
    Maxime uses this one method only."""

    def step(self, m: Measurement) -> tuple[float, float]:
        """One second of guiding. Returns the correction in SENSOR PIXELS (x, y), already
        passed through the dead band and the limit. Returns (0, 0) until the window is
        full. Whoever drives the mount converts pixels into mount commands: this module
        knows nothing about RA, Dec or guide rates.

        Updates the weights AFTER deciding the correction, never before: the correction
        must not wait for the training step.
        """
        ...


def evaluate(guider: Guider, night_file: str) -> float:
    """What the data side delivers, and the measure of the network side's work.
    Runs the guider inside a simulated night.
    Returns the RMS error in sensor pixels. Lower is better."""
    raise NotImplementedError


# ======================================================================================
# 7. Shared code, written once
# ======================================================================================
# TO DECIDE who owns these. Both halves need them and they MUST be the same code,
# otherwise the network is trained on windows different from the ones it will get at
# night. That is the classic mistake, and it produces no error message.
#
#   reference_frame.ReferenceFrame     stars -> displacement from frame 0   (already written)
#   build_window(buffer, scale, worm_period) -> array (WINDOW, INPUT_SIZE)
#
# Proposal: build_window lives in features.py, imported by both.
