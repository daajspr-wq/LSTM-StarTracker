"""
frontend_adapter.py - GuidingPipeline status -> the message star_tracker_frontend.py expects.

The format is the one of "Star tracker - backend to frontend interface.md" (repo root):

    GuidingPipeline.step(image)  ->  status (our fields)
    to_frontend(status, ...)     ->  {"iteration", "timestamp", "image", "stars", "guide_star",
                                      "target", "error", "prediction", "command", "lstm_loss",
                                      "loop_time_ms"}  + a few extra fields the frontend ignores

Field by field:
  iteration     counter given by the loop (+1 every message, 0 at each start)
  timestamp     Unix time at the end of the iteration
  image         the frame as an 8-bit JPEG in base64, already stretched for display
                (asinh stretch, Maxime's); every `image_every` messages, optionally shrunk
                by `image_scale` (all coordinates are then scaled the same way)
  stars         every detected star, {"x", "y"}
  guide_star    the reference star where it is now; null when the frame is not measured
  target        where the reference star was in the reference frame
  error         guide_star - target, pixels; null when not measured
  prediction    where the LSTM expects guide_star at the NEXT iteration (target + forecast)
  command       the correction sent, in arcsec, keys "ra" / "dec"  (see COMMAND below)
  lstm_loss     live loss of the forecast that targeted this frame (the model is pre-trained:
                there is no training step per iteration unless online adaptation is on)
  loop_time_ms  duration of the iteration
Extra fields (ignored by the frontend today, useful in logs): state, message, command_px,
command_axes, n_matched.

COMMAND: our correction is in pixels on the SENSOR axes. Until the camera-mount calibration
exists, it is sent as x -> "ra", y -> "dec", times the plate scale, and command_axes says
"sensor x/y, not calibrated". With a calibration (camera_angle_deg, flip), it is rotated
onto RA/Dec. Coordinates: pixels, origin top left, x right, y down (as detect_stars gives).
"""
import base64
import math
import time

import cv2
import numpy as np


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _pt(x, y, s=1.0):
    """A position in the image as sent: if the image is shrunk by s, pixel centres move
    as (x + 0.5) * s - 0.5."""
    if not (_finite(x) and _finite(y)):
        return None
    return {"x": (float(x) + 0.5) * s - 0.5, "y": (float(y) + 0.5) * s - 0.5}


def encode_image(img, scale=1.0, quality=80, lo_pct=30.0, hi_pct=99.99):
    """Raw frame (any bit depth) -> base64 JPEG, 8 bits, asinh-stretched for display.
    Black point at the 30th percentile and white point at the 99.99th (Maxime's notebook
    uses 1 and 99.7, which is right for detection plots but shows the sky as grey noise):
    the sky is dark, the stars stand out, and the JPEG is about 2x smaller."""
    img = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(img[::4, ::4], [lo_pct, hi_pct])     # subsampled: same result, 16x faster
    norm = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    gray = (np.arcsinh(10 * norm) / np.arcsinh(10) * 255).astype(np.uint8)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def command_to_mount(corr_px, plate_scale=1.1, camera_angle_deg=None, flip=False):
    """Correction in px (sensor axes) -> {"ra", "dec"} in arcsec, + a note on the axes."""
    cx, cy = corr_px
    if camera_angle_deg is None:
        return {"ra": cx * plate_scale, "dec": cy * plate_scale}, "sensor x/y, not calibrated"
    a = math.radians(camera_angle_deg)
    if flip:
        cy = -cy
    ra = (cx * math.cos(a) - cy * math.sin(a)) * plate_scale
    dec = (cx * math.sin(a) + cy * math.cos(a)) * plate_scale
    return {"ra": ra, "dec": dec}, f"RA/Dec, camera angle {camera_angle_deg:.1f} deg" + \
        (", flipped" if flip else "")


def to_frontend(status, iteration, image=None, image_every=1, image_scale=1.0,
                plate_scale=1.1, camera_angle_deg=None, flip=False, loop_time_ms=None):
    """Builds the frontend message from a GuidingPipeline status. JSON-safe (no NaN)."""
    s = image_scale
    tgt = status.get("target")
    target = _pt(tgt["x"], tgt["y"], s) if tgt else None
    err = status.get("error_px")
    error = {"x": float(err[0]) * s, "y": float(err[1]) * s} \
        if err and _finite(err[0]) and _finite(err[1]) else None
    guide_star = None
    if target and error:
        guide_star = {"x": target["x"] + error["x"], "y": target["y"] + error["y"]}
    fc = status.get("forecast_error_px")
    prediction = None
    if target and fc and _finite(fc[0]) and _finite(fc[1]):
        prediction = {"x": target["x"] + fc[0] * s, "y": target["y"] + fc[1] * s}
    command, axes = command_to_mount(status["correction_px"], plate_scale, camera_angle_deg, flip)
    loss = status.get("lstm_loss")
    if loop_time_ms is None:
        loop_time_ms = status.get("timing_ms", {}).get("total")
    msg = {
        "iteration": int(iteration),
        "timestamp": time.time(),
        "stars": [p for p in (_pt(st["x"], st["y"], s) for st in status.get("stars", [])) if p],
        "guide_star": guide_star,
        "target": target,
        "error": error,
        "prediction": prediction,
        "command": command,
        "lstm_loss": float(loss) if _finite(loss) and loss > 0 else None,
        "loop_time_ms": float(loop_time_ms) if _finite(loop_time_ms) else None,
        # extra, ignored by the frontend today
        "state": status.get("state"),
        "message": status.get("message", ""),
        "command_px": {"x": status["correction_px"][0], "y": status["correction_px"][1]},
        "command_axes": axes,
        "n_matched": status.get("n_matched"),
    }
    if image is not None and image_every > 0 and iteration % image_every == 0:
        msg["image"] = encode_image(image, scale=s)
    return msg
