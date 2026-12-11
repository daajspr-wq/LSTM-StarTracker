"""
guiding_pipeline.py - ONE call per camera frame: image in, correction + status out.

This is the entry point for the frontend and for the acquisition loop.

    from guiding_pipeline import GuidingPipeline

    pipe = GuidingPipeline(worm_period_s=600)          # LSTM controller, default model
    for image in camera:                               # 2-D numpy array, one per second
        status = pipe.step(image)
        mount.send(status["correction_px"])            # (dx, dy) in pixels, sensor axes
        frontend.show(pipe.to_json(status))

What happens inside step(image), in this order:
    1. calibration     preprocessing/preprocessing.py  preprocess_image   (if masters given)
    2. detection       preprocessing/star_detection.py detect_stars
    3. matching        preprocessing/star_matching.py  match_stars, against frame 0
                       -> pointing error (dx, dy) in px since the first frame
    4. controller      lstm/online_guider.py           OnlineGuider (our trained LSTM)
                       or a proportional controller (controller="p"), or none
    5. status          a plain dict (see STATUS_FIELDS), JSON-serialisable via to_json()

The correction is in PIXELS on the SENSOR axes, i.e. "move the field by this much".
Turning it into mount pulses (RA/Dec, guide rate, camera angle) is the job of devices/
and needs the camera-mount calibration; it is not done here.

The status fields are documented in pipeline/README.md (the contract with the frontend).
"""
import json
import math
import time

import numpy as np

import _paths  # noqa: F401  (lstm/ and preprocessing/ on the path)
from _paths import DEFAULT_CKPT
import star_detection                       # preprocessing/ (Maxime)
import star_matching                        # preprocessing/ (Maxime)
from reference_frame import Offset          # lstm/

SAT_AMP = 60000.0
STATUS_FIELDS = ("frame", "t", "state", "message", "error_px", "error_arcsec",
                 "correction_px", "forecast_error_px", "lstm_loss", "n_stars", "n_matched",
                 "target", "reference_star", "stars", "timing_ms")
STATES = ("reference", "warming_up", "guiding", "no_measurement", "lost")


def _reject_spurious(stars, noise):
    """Drops detections that cannot be stars. (Moved here from the imaging layer.)

    detect_stars thresholds at `nsigma * noise`. On a perfectly flat frame (noise zero:
    closed shutter, a constant image, a master dark) that threshold is 0, every pixel
    becomes a local maximum and the Gaussian fit returns "stars" of amplitude zero. A
    non-positive amplitude means there is no peak, so it is not a star.
    """
    if not noise or noise <= 0:
        return []
    kept = []
    for star in stars:
        if float(star.get("amp", 0.0)) <= 0.0:
            continue
        if not math.isfinite(float(star.get("fwhm", math.nan))):
            continue
        kept.append(star)
    return kept


# ======================================================================================
# Reference star and matching against frame 0 (with the repo's functions)
# ======================================================================================
def choose_reference(stars, shape, noise, rule="robust"):
    """'repo': Maxime's rule (sharpest star in the central half, reference_star.py).
    'robust': same, but only among clearly real stars (amplitude > 20 x noise, FWHM > 70 %
    of the frame median, not saturated): on simulated nights the repo rule picks a noise
    peak or a cosmic ray in ~19 % of frames. Returns an index, or None."""
    ny, nx = shape
    f = math.sqrt(0.5)
    central = [i for i, s in enumerate(stars)
               if abs(s["x"] - nx / 2) <= f * nx / 2 and abs(s["y"] - ny / 2) <= f * ny / 2]
    if not central:
        return None
    if rule == "robust":
        med = np.median([s["fwhm"] for s in stars])
        good = [i for i in central if 20 * noise < stars[i]["amp"] < 0.8 * 65535
                and stars[i]["fwhm"] > 0.7 * med]
        if good:
            central = good
    return min(central, key=lambda i: stars[i]["fwhm"])


class RepoReference:
    """Offset of a frame with respect to frame 0, with the repo's match_stars.

    match_stars compares two frames whose shift is below 25 px (estimate_global_shift).
    Against frame 0 the field can drift further, so the new stars are first moved back by
    the last known offset (prior), matched, and the prior added back."""

    def __init__(self, stars0, ref_idx):
        self.s0, self.ref_idx = stars0, ref_idx
        self.pos0 = np.array([[s["x"], s["y"]] for s in stars0])
        self.prior = np.zeros(2)
        self.ref_failures = 0

    def offset_of(self, stars):
        if len(stars) < 3 or len(self.s0) < 3:
            return Offset(0, 0, 0, 0, 0, np.nan, np.nan, False)
        moved = [dict(s, x=s["x"] - self.prior[0], y=s["y"] - self.prior[1]) for s in stars]
        try:
            matches, _ = star_matching.match_stars(self.s0, moved, self.ref_idx)
        except ValueError:                         # reference star not found in this frame
            self.ref_failures += 1
            matches = self._match_without_reference(moved)
        except Exception:
            matches = []
        if len(matches) < 3:
            return Offset(0, 0, 0, 0, len(matches), np.nan, np.nan, False)
        pb = np.array([[moved[j]["x"], moved[j]["y"]] for _, j, _ in matches])
        pa = self.pos0[[i for i, _, _ in matches]]
        d = pb - pa
        off = self.prior + np.median(d, axis=0)
        w = np.array([moved[j]["flux"] for _, j, _ in matches])
        offw = self.prior + (d * w[:, None]).sum(0) / w.sum()
        scatter = float(np.median(np.hypot(*(d - np.median(d, axis=0)).T)))
        self.prior = off
        return Offset(float(off[0]), float(off[1]), float(offw[0]), float(offw[1]),
                      len(matches), scatter,
                      float(np.median([s["fwhm"] for s in stars])), True)

    def _match_without_reference(self, moved):
        for r in range(len(self.s0)):              # any star of frame 0 that has a partner
            try:
                return star_matching.match_stars(self.s0, moved, r)[0]
            except ValueError:
                continue
        return []


# ======================================================================================
# The pipeline
# ======================================================================================
class GuidingPipeline:
    """controller : "lstm" (default), "lstm_adapt" (LSTM + online adaptation, experimental),
                    "p" (proportional, gain 0.6) or "none" (measure only, send nothing).
    ckpt          : trained model, default lstm/drift_lstm.pt.
    worm_period_s : worm period of the mount, from its datasheet (LSTM input).
    latency       : frames between exposure and correction applied (1 on our setup).
    plate_scale   : arcsec per pixel, only to report the error in arcsec too.
    lost_px       : error beyond which the star is considered lost.
    calibration   : optional dict(dark=..., flat=..., bias=...) of master frames.
    ref_rule      : "robust" (default) or "repo", see choose_reference().
    detect_kwargs : passed to star_detection.detect_stars (nsigma, fwhm_min, ...).
    max_stars_in_status : how many stars (brightest first) the status lists, for display.
    """

    def __init__(self, controller="lstm", ckpt=DEFAULT_CKPT, worm_period_s=600.0, latency=1,
                 plate_scale=1.1, lost_px=200.0, calibration=None, ref_rule="robust",
                 detect_kwargs=None, max_stars_in_status=50):
        self.controller_kind = controller
        self.ckpt, self.worm, self.latency = ckpt, worm_period_s, latency
        self.plate_scale, self.lost_px = plate_scale, lost_px
        self.calibration = calibration
        self.ref_rule = ref_rule
        self.detect_kwargs = detect_kwargs or {}
        self.max_stars = max_stars_in_status
        self._net = None
        self.reset()

    def reset(self):
        """Start a new guiding session: the next frame becomes the reference."""
        self.frame = 0
        self.t0 = None
        self.reference = None
        self.ref_star0 = None
        self.controller = self._make_controller()

    def _make_controller(self):
        kind = self.controller_kind
        if kind in ("lstm", "lstm_adapt"):
            import torch
            from online_guider import OnlineGuider
            from train import load_model
            torch.set_num_threads(1)            # one frame at a time: threads only add overhead
            if self._net is None:
                self._net = load_model(self.ckpt).eval()
            return OnlineGuider(net=self._net, latency=self.latency, worm_period_s=self.worm,
                                adapt=(kind == "lstm_adapt"))
        from closed_loop_eval import NullGuider, PGuider
        if kind == "p":
            return PGuider(latency=self.latency)
        if kind == "none":
            return NullGuider()
        raise ValueError(f"unknown controller {kind!r}")

    # ---------------------------------------------------------------------------------
    def step(self, image, t=None):
        """Processes one frame. image: 2-D array (raw ADU). t: exposure time in s
        (default: wall clock since the first frame). Returns the status dict."""
        tm = {}
        t_start = time.perf_counter()
        if t is None:
            now = time.monotonic()
            self.t0 = now if self.t0 is None else self.t0
            t = now - self.t0
        img = np.asarray(image, dtype=float)
        if self.calibration:
            import preprocessing as calib      # preprocessing/preprocessing.py
            c = self.calibration
            img = calib.preprocess_image(img, c["dark"], c["flat"], c["bias"])
        t1 = time.perf_counter(); tm["calibration"] = 1000 * (t1 - t_start)

        stars, _, noise = star_detection.detect_stars(img, **self.detect_kwargs)
        stars = _reject_spurious(stars, noise)
        t2 = time.perf_counter(); tm["detection"] = 1000 * (t2 - t1)

        e, n_matched, state, msg = None, 0, None, ""
        if self.reference is None:                               # first frame
            r = choose_reference(stars, img.shape, noise, self.ref_rule) if stars else None
            if r is None or len(stars) < 3:
                state, msg = "no_measurement", "not enough stars for a reference frame, retrying"
            else:
                self.reference = RepoReference(stars, r)
                self.ref_star0 = dict(stars[r])
                state, msg = "reference", f"reference frame set, {len(stars)} stars"
        else:
            o = self.reference.offset_of(stars)
            n_matched = o.n_matched
            if o.valid:
                e = np.array([o.dx, o.dy])
            else:
                state, msg = "no_measurement", "frame could not be matched to the reference"
        t3 = time.perf_counter(); tm["matching"] = 1000 * (t3 - t2)

        if self.reference is None:                # still no reference: send nothing
            corr = (0.0, 0.0)
        else:
            sat = any(s.get("amp", 0) >= SAT_AMP for s in stars)
            corr = self.controller.step_offset(t, e if state != "reference" else None, sat)
        t4 = time.perf_counter(); tm["controller"] = 1000 * (t4 - t3)
        tm["total"] = 1000 * (t4 - t_start)

        if state is None:
            if np.hypot(*e) > self.lost_px:
                state, msg = "lost", f"error above {self.lost_px:.0f} px: star lost"
            elif getattr(self.controller, "fs", None) is not None \
                    and self.controller.fs.window() is None:
                state, msg = "warming_up", "collecting the first 60 s before the LSTM can act"
            else:
                state = "guiding"

        fc = getattr(self.controller, "next_error", None)
        loss = getattr(self.controller, "live_loss", None)
        ref_now = None
        if self.ref_star0 is not None:
            off = e if e is not None else np.zeros(2)
            ref_now = {"x": self.ref_star0["x"] + off[0], "y": self.ref_star0["y"] + off[1],
                       "fwhm": self.ref_star0["fwhm"]}
        shown = sorted(stars, key=lambda s: -s["flux"])[:self.max_stars]
        status = {
            "frame": self.frame,
            "t": float(t),
            "state": state,
            "message": msg,
            "error_px": None if e is None else [float(e[0]), float(e[1])],
            "error_arcsec": None if e is None else [float(e[0] * self.plate_scale),
                                                    float(e[1] * self.plate_scale)],
            "correction_px": [float(corr[0]), float(corr[1])],
            "forecast_error_px": None if fc is None else [float(fc[0]), float(fc[1])],
            "lstm_loss": loss,
            "n_stars": len(stars),
            "n_matched": int(n_matched),
            "target": None if self.ref_star0 is None else
            {"x": float(self.ref_star0["x"]), "y": float(self.ref_star0["y"])},
            "reference_star": ref_now,
            "stars": [{k: float(s[k]) for k in ("x", "y", "fwhm", "fwhm_a", "fwhm_b",
                                                 "theta", "amp", "flux")} for s in shown],
            "timing_ms": {k: round(v, 2) for k, v in tm.items()},
        }
        self.frame += 1
        return status

    @staticmethod
    def to_json(status):
        """The status as a JSON string (what a web frontend would receive).
        NaN / infinity, which JSON does not allow, become null."""
        def clean(v):
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            if isinstance(v, (float, np.floating)):
                return float(v) if math.isfinite(v) else None
            if isinstance(v, np.integer):
                return int(v)
            return v
        return json.dumps(clean(status), allow_nan=False)
