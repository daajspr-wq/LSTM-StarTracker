#!/usr/bin/env python3
"""
synth_nights.py - Synthetic-night generator to pre-train the guiding LSTM.

Every night draws its parameters at random from wide distributions (domain randomization),
so pre-training does not inherit the statistical "signature" of any real night.
Optionally a PREVIOUS NIGHT is used as an anchor: its drift, worm period, periodic-error
amplitude and seeing are estimated and the random ranges are centred on them
(widened by a spread factor, random signs). Its samples are never copied into the dataset.

Physical model (arcseconds, mount axes RA/Dec, ~1 s step):

  drift d(t) = polar-misalignment drift (linear + curvature)
             + worm-gear periodic error (fundamental + harmonics, modulated amplitude)
             + secondary gear
             + slow flexure / wind (Ornstein-Uhlenbeck process)
             + wind gusts (exponentially decaying impulses)

  true error      e(t)     = d(t) - c(t)          c = corrections actually executed
  measured error  e_obs(t) = e(t) + AR(1) seeing (+ extra noise if the star is saturated)
  lost frames (clouds, star not found) -> e_obs = NaN, valid = 0

  actuator: clamp to max_corr = guide_rate * 15.04"/s * max_pulse,
            dead band, mechanical backlash, per-axis gain error.
  latency:  the correction sent at frame i uses the measurement of frame i - latency
            (the camera -> backend -> mount chain may take longer than 1 s).

  correction policy (only to produce varied data, it is NOT the controller):
    first calib_s seconds with no corrections (as in the real night's collection phase),
    then 'prop' (noisy proportional), 'random' or 'none'.

The backend only sees what it would really see: e_obs, u_app (commanded correction after
clamp), dt, saturation/valid flags. The *_true fields are for evaluation only.

Usage:
  python synth_nights.py --nights 300 --out data/synth --seed 0
  python synth_nights.py --nights 300 --out data/synth --reference prev_night.csv --ref-frac 0.5
  python synth_nights.py --nights 3 --out data/preview --seed 1 --preview

Reference CSV format (one row per frame, open-loop or reconstructed open-loop error):
  t, err_ra, err_dec        seconds, arcsec, arcsec
"""
import argparse
import csv
import json
import math
import os

import numpy as np

from collections import deque
from dataclasses import dataclass

from star_field import StarField, sample_field_params, effective_noise_px
from interfaces import Measurement, clamp_correction
from reference_frame import ReferenceFrame

SIDEREAL = 15.041          # arcsec/s
OMEGA_RAD = 7.2921159e-5   # rad/s, same thing in radians
ARCSEC_PER_RAD = 206264.806


# --------------------------------------------------------------------------------------
# Anchoring on a previous night
# --------------------------------------------------------------------------------------
def estimate_reference(path: str) -> dict:
    """Estimate drift, seeing, worm period and periodic-error amplitude from a recorded night."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = data["t"].astype(float)
    e = np.column_stack([data["err_ra"], data["err_dec"]]).astype(float)
    ok = ~np.isnan(e).any(axis=1)
    t, e = t[ok], e[ok]
    est = {"duration_s": float(t[-1] - t[0])}

    # drift: linear fit per axis
    A = np.column_stack([t - t[0], np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    est["drift_ra"], est["drift_dec"] = float(coef[0, 0]), float(coef[0, 1])

    # seeing: robust std of frame-to-frame differences / sqrt(2)
    de = np.diff(e, axis=0)
    mad = np.median(np.abs(de - np.median(de, axis=0)), axis=0)
    est["seeing_sigma"] = float(np.mean(1.4826 * mad / np.sqrt(2)))

    # worm period: FFT peak of the detrended RA residual on a uniform 1 s grid
    tq = t - t[0]
    resid = e[:, 0] - np.polyval(np.polyfit(tq, e[:, 0], 2), tq)
    grid = np.arange(0, tq[-1], 1.0)
    r = np.interp(grid, tq, resid)
    if tq[-1] >= 2 * 240:  # need at least two periods of the shortest plausible worm
        f = np.fft.rfftfreq(len(r), 1.0)
        pw = np.abs(np.fft.rfft(r - r.mean())) ** 2
        band = (f >= 1 / min(900, tq[-1] / 2)) & (f <= 1 / 240)
        if band.any():
            P0 = float(1 / f[band][np.argmax(pw[band])])
            # refine: least-squares sinusoid fit on a fine grid around the FFT peak
            rc = r - r.mean()

            def fit(P):
                S = np.column_stack([np.sin(2 * np.pi * grid / P), np.cos(2 * np.pi * grid / P),
                                     np.ones_like(grid)])
                ab, *_ = np.linalg.lstsq(S, rc, rcond=None)
                return float(np.hypot(ab[0], ab[1]))

            cands = np.linspace(0.85 * P0, 1.15 * P0, 121)
            amps = [fit(P) for P in cands]
            P = float(cands[int(np.argmax(amps))])
            est["worm_period_s"] = P
            est["pe_pp_arcsec"] = 2 * max(amps)  # fundamental only: harmonics add a little more
    return est


# --------------------------------------------------------------------------------------
# Night parameters
# --------------------------------------------------------------------------------------
def sample_params(rng: np.random.Generator, ref: dict | None = None, spread: float = 3.0,
                  max_shift_px: float = 25.0, lost_px: float = 200.0,
                  plate_scale: float = 1.1, max_misalign_deg: float = 1.0,
                  wind: bool = False) -> dict:
    """Draw one night's parameters. With `ref`, the anchored quantities are drawn
    log-uniformly in [est/spread, est*spread] (signs random); everything else stays wide."""

    def logu(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    def sgn():
        return float(rng.choice([-1.0, 1.0]))

    def around(key, lo, hi, default_lo, default_hi):
        if ref and ref.get(key) is not None and abs(ref[key]) > 0:
            v = abs(ref[key])
            return logu(max(v / spread, lo), min(v * spread, hi))
        return logu(default_lo, default_hi)

    n_harm = int(rng.integers(1, 5))  # harmonics beyond the fundamental
    if ref and ref.get("worm_period_s"):
        P = float(np.clip(ref["worm_period_s"] * rng.uniform(0.7, 1.3), 120, 1500))
    else:
        P = float(rng.uniform(240, 900))

    p = {
        "anchored": bool(ref),
        # time
        "duration_s": float(rng.uniform(1800, 7200)),
        "dt_nominal": 1.0,
        "dt_jitter": float(rng.uniform(0.005, 0.05)),
        "drop_prob": float(rng.uniform(0.0, 0.02)),
        # polar misalignment: the mount axis misses the celestial pole by an angle
        # drawn UNIFORMLY OVER THE SOLID ANGLE inside a cone of max_misalign_deg, so the
        # direction is random in 3D and small errors are not over-represented.
        # Drift is then not a free parameter: it follows from the geometry, and it
        # changes during the night as the target moves across the sky.
        "misalign_deg": float(max_misalign_deg * np.sqrt(rng.random())),
        "misalign_phi": float(rng.uniform(0, 2 * np.pi)),
        "target_dec_deg": float(rng.uniform(-30, 85)),
        "hour_angle0_deg": float(rng.uniform(-75, 75)),
        # worm-gear periodic error
        "worm_period_s": P,
        "pe_pp_arcsec": around("pe_pp_arcsec", 0.5, 80.0, 2.0, 40.0),
        "pe_harm_rel": [float(rng.uniform(0, 0.5) / (k + 2)) for k in range(n_harm)],
        "pe_phases": [float(rng.uniform(0, 2 * np.pi)) for _ in range(n_harm + 1)],
        "pe_mod_depth": float(rng.uniform(0, 0.25)),
        "pe_mod_period_s": float(rng.uniform(1800, 7200)),
        "gear2_ratio": float(rng.uniform(3, 10)),
        "gear2_rel": float(rng.uniform(0, 0.2)),
        "gear2_phase": float(rng.uniform(0, 2 * np.pi)),
        "dec_pe_frac": float(rng.uniform(0, 0.15)),
        # slow flexure / wind (OU)
        "ou_sigma": logu(0.005, 0.08),  # "/sqrt(s)
        "ou_tau_s": float(rng.uniform(30, 900)),
        # gusts (off by default: --wind turns them back on)
        "gust_rate": float(rng.uniform(0, 1 / 200)) if wind else 0.0,  # events/s
        "gust_amp": logu(0.3, 4.0),
        "gust_tau_s": float(rng.uniform(1, 8)),
        # seeing
        "seeing_sigma": around("seeing_sigma", 0.15, 5.0, 0.3, 2.5),
        "seeing_ar": float(rng.uniform(0, 0.6)),
        "seeing_var_depth": float(rng.uniform(0, 0.4)),
        "seeing_var_period_s": float(rng.uniform(1200, 7200)),
        # star saturation
        "sat_prob": float(rng.uniform(0, 0.08)),
        "sat_noise_mult": float(rng.uniform(2, 5)),
        # actuator
        # The authority limit is NOT set by guide_rate x max_pulse: the real system can
        # move much further in one second (rate commands, not just guide pulses). The cap
        # is a safety limit WE impose, expressed in pixels on the sensor and therefore
        # independent of the camera scale: max_shift_px.
        "guide_rate": float(rng.uniform(0.25, 1.0)),  # x sidereal, describes the actuator
        "max_pulse_s": float(rng.uniform(0.15, 0.35)),
        "backlash_ra": float(rng.uniform(0, 1.0)),
        "backlash_dec": float(rng.uniform(0, 8.0)),
        "gain_err_ra": float(rng.uniform(0.85, 1.15)),
        "gain_err_dec": float(rng.uniform(0.85, 1.15)),
        # data-generation policy
        "calib_s": float(rng.uniform(90, 300)),
        "policy": str(rng.choice(["prop", "random", "none"], p=[0.6, 0.25, 0.15])),
        "policy_gain": float(rng.uniform(0.3, 1.0)),
        "policy_dither_px": float(rng.uniform(0, 0.8)),   # absolute, NOT a fraction of the cap
        "deadband_px": float(rng.uniform(0, 0.25)),
        # camera
        "plate_scale": plate_scale,                   # "/px, fixed by the camera
        "cam_rot": float(rng.uniform(0, 2 * np.pi)),
        "cam_flip": bool(rng.random() < 0.5),
    }
    # safety cap on one second of correction, fixed in pixels and converted for this night
    p["max_shift_px"] = max_shift_px
    p["lost_px"] = lost_px
    p["max_corr"] = max_shift_px * p["plate_scale"]
    # estimated period (on the real night it comes from the FFT of the collection phase)
    p["worm_period_est_s"] = p["worm_period_s"] * float(1 + rng.normal(0, 0.01))
    return p


# --------------------------------------------------------------------------------------
# Drift components
# --------------------------------------------------------------------------------------
def polar_drift(t, p):
    """Drift produced by a mount whose polar axis misses the celestial pole.

    The sky turns about the true pole at the sidereal rate; the mount turns about its own
    axis at the same rate. What is left over is a residual rotation w = OMEGA * (p - m),
    and the star image moves at  v = w x s,  where s is the direction of the target.

    Two things follow for free, and both are real:
      - the drift CHANGES during the night, because s rotates as the hour angle grows;
      - the field ROTATES about the target at the rate  w . s,  so the stars do not all
        share exactly the same displacement.

    Returns the drift rate on the RA and Dec axes in arcsec/s, and the field rotation
    rate in rad/s.
    """
    th, phi = math.radians(p["misalign_deg"]), p["misalign_phi"]
    dec = math.radians(p["target_dec_deg"])
    m = np.array([math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)])
    w = OMEGA_RAD * (np.array([0.0, 0.0, 1.0]) - m)          # residual rotation, rad/s

    H = math.radians(p["hour_angle0_deg"]) + OMEGA_RAD * t   # hour angle grows with time
    cd, sd = math.cos(dec), math.sin(dec)
    s_hat = np.stack([cd * np.cos(H), cd * np.sin(H), np.full_like(H, sd)], axis=1)
    v = np.cross(np.broadcast_to(w, s_hat.shape), s_hat)     # rad/s, perpendicular to s

    e_H = np.stack([-np.sin(H), np.cos(H), np.zeros_like(H)], axis=1)
    e_dec = np.stack([-sd * np.cos(H), -sd * np.sin(H), np.full_like(H, cd)], axis=1)
    return ((v * e_H).sum(1) * ARCSEC_PER_RAD,
            (v * e_dec).sum(1) * ARCSEC_PER_RAD,
            (np.broadcast_to(w, s_hat.shape) * s_hat).sum(1))


def periodic_error(t, p):
    P = p["worm_period_s"]
    ph = p["pe_phases"]

    def wave(tt):
        w = np.sin(2 * np.pi * tt / P + ph[0])
        for k, r in enumerate(p["pe_harm_rel"]):
            w += r * np.sin(2 * np.pi * (k + 2) * tt / P + ph[k + 1])
        w += p["gear2_rel"] * np.sin(2 * np.pi * p["gear2_ratio"] * tt / P + p["gear2_phase"])
        return w

    one = wave(np.linspace(0, P, 2000))
    scale = p["pe_pp_arcsec"] / (one.max() - one.min())
    mod = 1 + p["pe_mod_depth"] * np.sin(2 * np.pi * t / p["pe_mod_period_s"])
    return scale * mod * wave(t)


def ou_process(t, dt, sigma, tau, rng):
    x = np.zeros(len(t))
    for i in range(1, len(t)):
        a = math.exp(-dt[i] / tau)
        x[i] = x[i - 1] * a + sigma * math.sqrt(tau / 2 * (1 - a * a)) * rng.normal()
    return x


def gusts(t, p, rng):
    g = np.zeros((len(t), 2))
    n = rng.poisson(p["gust_rate"] * t[-1])
    for t0 in rng.uniform(0, t[-1], n):
        amp = rng.exponential(p["gust_amp"])
        ang = rng.uniform(0, 2 * np.pi)
        m = t >= t0
        prof = amp * np.exp(-(t[m] - t0) / p["gust_tau_s"])
        g[m, 0] += prof * math.cos(ang)
        g[m, 1] += prof * math.sin(ang)
    return g


# --------------------------------------------------------------------------------------
# One night
# --------------------------------------------------------------------------------------
def simulate_night(p: dict, rng: np.random.Generator, latency: int = 1, field=None,
                   guider=None, on_frame=None) -> dict:
    """field = optional StarField (star_field.py).

    Without it: the observed error is the true error plus an assumed noise.
    With it:    stars are generated in Maxime's format, matched against frame 0 with
                reference_frame, and the observed error is whatever comes out. Measurement
                noise then becomes a CONSEQUENCE of the star field instead of a parameter,
                and the chain  stars -> reference_frame -> measurement  is tested in daylight.

    With a star field, frame 0 defines the reference: it is not a measurement, so
    e_obs[0] stays NaN and must not enter the buffer.

    guider = optional object with step(measurement) -> (dx, dy) in sensor pixels.
    When given, it REPLACES the built-in policy and the loop becomes a true closed loop
    around it: the correction it returns changes where the star is at the next frame,
    which changes what it sees, and so on. This is the only honest way to score a
    controller. It needs a star field, because the guider is handed the star list exactly
    as the preprocessing will deliver it. At frame i the guider receives the measurement
    of frame i - latency, which is the pipeline delay.

    on_frame = optional callback(i, t, stars, truth, e_true_px), called once per frame with
    the star list exactly as measured and the full truth of the field. It is how the images
    are drawn (image_model.py). It must not touch `rng`, or the dataset would change.
    """
    if guider is not None and field is None:
        raise ValueError("a guider needs --stars: it is handed star lists, not offsets")
    n = int(p["duration_s"] / p["dt_nominal"])
    dt = np.clip(p["dt_nominal"] + rng.normal(0, p["dt_jitter"], n), 0.8, 1.2)
    dt[0] = p["dt_nominal"]   # not 0: it would be an outlier as a feature
    t = np.cumsum(dt) - dt[0]

    # true drift
    pe = periodic_error(t, p)
    v_ra, v_dec, rot_rate = polar_drift(t, p)        # arcsec/s, arcsec/s, rad/s
    d = np.zeros((n, 2))
    d[:, 0] = np.cumsum(v_ra * dt) + pe
    d[:, 1] = np.cumsum(v_dec * dt) + p["dec_pe_frac"] * pe
    field_rot = np.cumsum(rot_rate * dt)             # rad, rotation of the field
    d[:, 0] += ou_process(t, dt, p["ou_sigma"], p["ou_tau_s"], rng)
    d[:, 1] += ou_process(t, dt, p["ou_sigma"], p["ou_tau_s"], rng)
    d += gusts(t, p, rng)
    d -= d[0]  # the night starts centred

    # measurement noise: AR(1) seeing with slowly varying variance
    sig = p["seeing_sigma"] * (1 + p["seeing_var_depth"] * np.sin(2 * np.pi * t / p["seeing_var_period_s"]))
    ar = p["seeing_ar"]
    noise = np.zeros((n, 2))
    for i in range(n):
        prev = noise[i - 1] if i else 0.0
        noise[i] = ar * prev + math.sqrt(1 - ar * ar) * sig[i] * rng.normal(size=2)
    sat = rng.random(n) < p["sat_prob"]
    noise[sat] *= p["sat_noise_mult"]
    valid = rng.random(n) >= p["drop_prob"]

    # arcsec (mount axes) to pixels (sensor axes) and back
    R = np.array([[math.cos(p["cam_rot"]), -math.sin(p["cam_rot"])],
                  [math.sin(p["cam_rot"]), math.cos(p["cam_rot"])]])
    M = R @ np.diag([1.0, -1.0 if p["cam_flip"] else 1.0])   # orthogonal
    ps = p["plate_scale"]
    ref = None
    n_matched = np.zeros(n, int)
    fwhm_px = np.full(n, np.nan)
    scatter_px = np.full(n, np.nan)

    def to_px(v):        # arcsec on mount axes -> pixels on sensor axes
        return (v @ M.T) / ps

    def to_mount(v):     # pixels on sensor axes -> arcsec on mount axes
        return ps * (v @ M)

    noise_px = to_px(noise)

    # closed loop with the data-generation policy.
    # EVERYTHING the backend sees or commands is in PIXELS on the sensor axes (x, y),
    # because that is what the preprocessing delivers and what the safety cap is set in.
    # The physics (drift, backlash, gain error) stays on the mount axes in arcsec, which
    # is where it actually happens: conversion happens at the boundary, every frame.
    max_c, db = p["max_shift_px"], p["deadband_px"]
    back = np.array([p["backlash_ra"], p["backlash_dec"]])
    gain = np.array([p["gain_err_ra"], p["gain_err_dec"]])
    slack = np.zeros(2)
    last_dir = rng.choice([-1.0, 1.0], size=2)
    c = np.zeros(2)

    pending = deque(maxlen=latency + 1)   # star lists waiting to reach the guider
    e_true_mount = np.zeros((n, 2))       # arcsec, mount axes: internal only
    e_true = np.zeros((n, 2))             # pixels, sensor axes
    e_obs = np.full((n, 2), np.nan)       # pixels, sensor axes
    u_cmd = np.zeros((n, 2))
    u_app = np.zeros((n, 2))
    u_eff = np.zeros((n, 2))
    guiding = t >= p["calib_s"]

    n_done = n
    for i in range(n):
        e_true_mount[i] = d[i] - c
        e_true[i] = to_px(e_true_mount[i])
        if math.hypot(*e_true[i]) > p["lost_px"]:
            # the star has drifted too far: in reality the session stops here and the
            # operator re-centres. Keeping the runaway would fill the dataset with frames
            # where nothing is measurable and no correction ever arrives.
            n_done = i
            break
        if field is None:
            if valid[i]:
                e_obs[i] = e_true[i] + noise_px[i]
        else:
            stars = field.render(e_true[i], sig[i] / ps, rng, rot_rad=field_rot[i])
            if on_frame is not None:
                on_frame(i, t[i], stars, field.last_truth, e_true[i].copy())
            if ref is None:
                ref = ReferenceFrame(stars)          # frame 0 defines the origin
                valid[i] = False                     # not a measurement
            else:
                o = ref.offset_of(stars)
                valid[i] = o.valid
                n_matched[i] = o.n_matched
                fwhm_px[i] = o.fwhm_median
                scatter_px[i] = o.scatter_px
                if o.valid:
                    e_obs[i] = (o.dx, o.dy)       # already pixels, sensor axes
            # saturated if at least one star has hit the sensor ceiling
            sat[i] = any(s["amp"] >= field.p["sat_amp"] for s in stars)
            pending.append((t[i], stars))
        j = i - latency  # measurement available now
        meas_ok = j >= 0 and valid[j]

        u = np.zeros(2)
        if guider is not None:
            if len(pending) == pending.maxlen:          # the delayed measurement is ready
                tm, sm = pending[0]
                u = np.asarray(guider.step(Measurement(t=tm, stars=sm)), float)
        elif guiding[i] and p["policy"] != "none":
            if p["policy"] == "prop":
                if meas_ok:
                    u = p["policy_gain"] * e_obs[j] / (1 + latency)
                u = u + rng.normal(0, p["policy_dither_px"], 2)
            else:  # random
                u = rng.normal(0, 2.0, 2)        # "random" policy: a couple of pixels
        u_cmd[i] = u
        # the SAME function the guider will use, imported from interfaces.py
        ua = np.array(clamp_correction(u[0], u[1], max_c, db))
        u_app[i] = ua

        # the command goes to the mount, so it is converted to the mount axes, where
        # backlash and gain error live (they belong to the RA and Dec gear trains)
        ua_mount = to_mount(ua)
        eff = np.zeros(2)
        for ax in range(2):
            if ua_mount[ax] == 0:
                continue
            sgn = math.copysign(1.0, ua_mount[ax])
            if sgn != last_dir[ax]:
                slack[ax] = back[ax]
                last_dir[ax] = sgn
            used = min(abs(ua_mount[ax]), slack[ax])
            slack[ax] -= used
            eff[ax] = sgn * (abs(ua_mount[ax]) - used) * gain[ax]
        u_eff[i] = to_px(eff)          # what the mechanics really did, in pixels
        c = c + eff                    # the correction acts before the next frame

    if n_done < n:   # night cut short: keep only the usable part
        sl = slice(0, n_done)
        t, dt, valid, sat, guiding = t[sl], dt[sl], valid[sl], sat[sl], guiding[sl]
        d, e_true, e_true_mount = d[sl], e_true[sl], e_true_mount[sl]
        e_obs, u_cmd, u_app, u_eff = e_obs[sl], u_cmd[sl], u_app[sl], u_eff[sl]
        n_matched, fwhm_px, scatter_px = n_matched[sl], fwhm_px[sl], scatter_px[sl]

    # open-loop position as the backend reconstructs it (it knows neither backlash nor gain error)
    cum_app_prev = np.vstack([np.zeros((1, 2)), np.cumsum(u_app, axis=0)[:-1]])
    ol_obs = e_obs + cum_app_prev

    return {
        "units": np.array("pixels, sensor axes x and y"),
        "t": t, "dt": dt, "valid": valid, "sat": sat, "guiding": guiding,
        "e_obs": e_obs, "u_cmd": u_cmd, "u_app": u_app, "ol_obs": ol_obs,
        "n_matched": n_matched, "fwhm_px": fwhm_px, "scatter_px": scatter_px,
        # evaluation only: not available on a real night
        "d_true": to_px(d), "e_true": e_true, "u_eff": u_eff,
        # internal, arcsec on mount axes: only to check the physics
        "e_true_mount": e_true_mount,
    }


# --------------------------------------------------------------------------------------
# LSTM features and target
# --------------------------------------------------------------------------------------
FEATURES = ["ol_x", "ol_y", "u_x", "u_y", "dt", "worm_sin", "worm_cos", "sat", "valid"]


def window_scale(night: dict, calib_s: float, L: int = 60) -> np.ndarray:
    """Per-axis scale used to normalise the network inputs, in pixels.

    It must match the SIZE OF WHAT THE NETWORK SEES, which is the open-loop position
    measured from the mean of its own 60 s window. Scaling by the measurement noise
    instead is a trap: with 40 stars the noise is ~0.2 px while the window-relative
    excursion is tens of pixels, so the inputs would reach +-100 and the LSTM gates,
    which flatten beyond about +-3, would stop responding and training would stall.

    Estimated only from the collection phase of that night, as the robust spread of the
    open-loop position around a rolling mean of length L.
    """
    ol, t = night["ol_obs"], night["t"]
    m = (t < calib_s) & ~np.isnan(ol).any(axis=1)
    x = ol[m]
    if len(x) < L + 5:                       # collection phase too short: fall back
        x = ol[~np.isnan(ol).any(axis=1)][:max(L + 5, 120)]
    k = np.ones(L) / L
    dev = np.column_stack([x[:, a] - np.convolve(x[:, a], k, mode="same") for a in (0, 1)])
    dev = dev[L // 2: len(dev) - L // 2]     # drop the edges, where the mean is incomplete
    mad = np.median(np.abs(dev - np.median(dev, axis=0)), axis=0)
    return np.maximum(1.4826 * mad, 0.05)


def adaptive_scale(night: dict, calib_s: float, L: int = 60, every: int = 60) -> np.ndarray:
    """Per-frame normalisation scale, in pixels, shape (N, 2).

    Same quantity as window_scale, but recomputed as the night goes on and using ONLY
    the past, so the value at frame j is exactly what the guider could compute live at
    frame j. That matters twice over: conditions change during a night (a gust, worse
    seeing, the target rising), and a scale estimated once at the start can be ten times
    too small by the end, which pushes the inputs far outside the range where the LSTM
    gates still respond.
    """
    ol, t = night["ol_obs"], night["t"]
    n = len(ol)
    ok = ~np.isnan(ol).any(axis=1)
    k = np.ones(L) / L
    dev = np.full((n, 2), np.nan)
    for a in (0, 1):
        x = np.where(ok, ol[:, a], np.nan)
        x = np.where(np.isnan(x), np.nanmean(x[ok][:L]) if ok.any() else 0.0, x)
        dev[:, a] = x - np.convolve(x, k, mode="same")

    base = window_scale(night, calib_s, L)
    scale = np.tile(base, (n, 1))
    for j in range(L, n, every):
        d = dev[L // 2:j][ok[L // 2:j]]
        if len(d) < L:
            continue
        mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
        scale[j:] = np.maximum(1.4826 * mad, 0.05)
    return scale


def soft_clip(x, knee: float = 5.0):
    """Bounds the inputs without distorting the normal range: below the knee it is almost
    the identity, above it flattens out. A gust can otherwise push one window to +-30,
    and a single input that large saturates the gates and produces a useless gradient."""
    return knee * np.tanh(x / knee)


def make_windows(night: dict, worm_period_est: float, scale: np.ndarray,
                 L: int = 60, latency: int = 1, stride: int = 5, start_s: float = 0.0):
    """
    Sequence-to-one windows, one per time j of the latest available measurement.

    Input (L steps, frames j-L+1 .. j):
        ol_rel = (ol_obs - ref) / scale   open-loop position relative to the window
                 ref = mean of the valid ol_obs of the window (past only: no leak)
        u      = correction applied at that frame / scale
        dt, worm phase sin/cos, saturation flag, valid flag
    Target:
        y = (ol_obs[j + h] - ref) / scale,   h = latency + 1
        (where the star will be, with no new correction, when the correction takes effect)

    At run time (frame t, latest measurement j = t - latency):
        u_t = ref + y_hat * scale - C(t)      C(t) = sum of all corrections already sent
        then clamp to +-max_corr. The correction comes straight from the network.

    Returns Xw (N,L,9), Yw (N,2), Yclean (N,2) [same target without measurement noise], J (N,)
    """
    h = latency + 1
    scale = np.asarray(scale, float)
    per_frame = scale.ndim == 2          # (N,2) from adaptive_scale, or (2,) constant
    ol, t = night["ol_obs"], night["t"]
    ph = 2 * np.pi * t / worm_period_est
    sc_all = scale if per_frame else np.tile(scale, (len(ol), 1))
    base = np.column_stack([soft_clip(night["u_app"] / sc_all), night["dt"], np.sin(ph), np.cos(ph),
                            night["sat"].astype(float),
                            (~np.isnan(ol).any(axis=1)).astype(float)])
    # same quantity as the backend's, without measurement noise (evaluation only)
    cum_prev = np.vstack([np.zeros((1, 2)), np.cumsum(night["u_app"], axis=0)[:-1]])
    d = night["e_true"] + cum_prev
    Xs, Ys, Yc, Js = [], [], [], []
    n = len(ol)
    for j in range(L - 1, n - h, stride):
        if t[j] < start_s:
            continue
        w = ol[j - L + 1:j + 1]
        ok = ~np.isnan(w).any(axis=1)
        tgt = ol[j + h]
        if ok.sum() < L // 2 or np.isnan(tgt).any():
            continue
        sc = sc_all[j]
        ref = w[ok].mean(axis=0)
        rel = soft_clip(np.where(ok[:, None], (w - ref) / sc, 0.0))
        Xs.append(np.column_stack([rel, base[j - L + 1:j + 1]]))
        Ys.append((tgt - ref) / sc)
        dw = d[j - L + 1:j + 1][ok].mean(axis=0)
        Yc.append((d[j + h] - dw) / sc)
        Js.append(j)
    return (np.asarray(Xs, np.float32), np.asarray(Ys, np.float32),
            np.asarray(Yc, np.float32), np.asarray(Js))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def split_map(seed: int, nights: int, fractions=(0.8, 0.1, 0.1)) -> dict:
    """Which split each night index belongs to. Same rule the generator uses, exposed so
    the evaluator can pick exactly the test nights without reading the folders."""
    order = np.random.default_rng(seed).permutation(nights)
    n_tr, n_va = int(fractions[0] * nights), int(fractions[1] * nights)
    return {int(i): ("train" if k < n_tr else "val" if k < n_tr + n_va else "test")
            for k, i in enumerate(order)}


def make_night(seed: int, index: int, opts: dict, ref: dict | None = None, guider=None,
               on_frame=None):
    """Build night number `index` of the run started with `seed`, exactly as the generator
    would. Same arguments give the same night, which is what lets the evaluator replay a
    night with a different controller in the loop and compare like with like."""
    nrng = np.random.default_rng([seed, index])
    use_ref = ref if (ref and nrng.random() < opts.get("ref_frac", 0.5)) else None
    p = sample_params(nrng, use_ref, opts.get("ref_spread", 3.0), opts["max_shift_px"],
                      opts["lost_px"], opts["plate_scale"], opts["max_misalign_deg"],
                      opts["wind"])
    field = None
    if opts["stars"]:
        fp = sample_field_params(nrng, opts["stars_mean"], opts["stars_sigma"])
        field = StarField(fp, nrng)
        p.update({f"field_{k}": v for k, v in fp.items()})
        p["noise_eff_px"] = effective_noise_px(field, p["seeing_sigma"] / p["plate_scale"])
    night = simulate_night(p, nrng, opts["latency"], field, guider, on_frame)
    p.update(latency=opts["latency"], seed=seed, index=index, opts=opts)
    return night, p


def save_night(path, night, p):
    np.savez_compressed(path, **night)
    with open(path.replace(".npz", ".json"), "w") as f:
        json.dump(p, f, indent=1)


def preview(night, p, out_png, latency=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scale = window_scale(night, p["calib_s"])
    X, Y, Yc, J = make_windows(night, p["worm_period_est_s"], scale, latency=latency, stride=1)
    t = night["t"] / 60
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(t, night["d_true"][:, 0], label="x", lw=1)
    ax[0].plot(t, night["d_true"][:, 1], label="y", lw=1)
    ax[0].set_ylabel('true drift [px]')
    ax[0].set_title(f"Synthetic night: policy={p['policy']}, worm P={p['worm_period_s']:.0f}s, "
                    f"PE p-p={p['pe_pp_arcsec']:.1f}\", seeing={p['seeing_sigma']:.2f}\"")
    ax[1].plot(t, night["e_obs"][:, 0], ".", ms=1, label="x measured")
    ax[1].plot(t, night["e_true"][:, 0], lw=1, label="x true")
    ax[1].set_ylabel('error [px]')
    ax[2].plot(t, night["u_app"][:, 0], lw=0.6, label="x")
    ax[2].plot(t, night["u_app"][:, 1], lw=0.6, label="y")
    ax[2].axhline(p["max_corr"], ls="--", c="k", lw=0.6)
    ax[2].axhline(-p["max_corr"], ls="--", c="k", lw=0.6)
    ax[2].set_ylabel('applied correction [px]')
    tj = night["t"][J] / 60
    ax[3].plot(tj, Y[:, 0], ".", ms=1, label="x target (noisy)")
    ax[3].plot(tj, Yc[:, 0], lw=1, label="x target without noise")
    ax[3].set_ylabel("normalised target")
    ax[3].set_xlabel("time [min]")
    for a in ax:
        a.axvline(p["calib_s"] / 60, c="r", lw=0.8)
        a.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=300)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="0.8,0.1,0.1")
    ap.add_argument("--latency", type=int, default=1,
                    help="frames of delay between measurement and correction in your pipeline")
    ap.add_argument("--reference", default=None,
                    help="CSV of a previous night (t, err_ra, err_dec) used to anchor the ranges")
    ap.add_argument("--ref-frac", type=float, default=0.5,
                    help="share of nights anchored on the reference; the rest use the wide prior")
    ap.add_argument("--ref-spread", type=float, default=3.0,
                    help="anchored quantities drawn in [est/spread, est*spread]")
    ap.add_argument("--max-shift-px", type=float, default=25.0,
                    help="safety cap on one second of correction, in sensor pixels")
    ap.add_argument("--lost-px", type=float, default=200.0,
                    help="beyond this drift the star counts as lost and the night is cut")
    ap.add_argument("--plate-scale", type=float, default=1.1,
                    help="arcsec per pixel of the guiding camera")
    ap.add_argument("--max-misalign-deg", type=float, default=1.0,
                    help="largest polar misalignment of the mount axis, degrees")
    ap.add_argument("--wind", action="store_true", help="enable wind gusts (off by default)")
    ap.add_argument("--stars-mean", type=float, default=18.0,
                    help="mean number of DETECTED stars per frame")
    ap.add_argument("--stars-sigma", type=float, default=5.0,
                    help="standard deviation of that number across nights")
    ap.add_argument("--stars", action="store_true",
                    help="emit star lists in Maxime's format and measure with reference_frame.ReferenceFrame")
    ap.add_argument("--preview", action="store_true", help="save a PNG for every night")
    a = ap.parse_args()

    ref = None
    if a.reference:
        ref = estimate_reference(a.reference)
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "reference_estimates.json"), "w") as f:
            json.dump(ref, f, indent=1)
        print("reference estimates:", json.dumps(ref))

    fr = [float(x) for x in a.split.split(",")]
    split_of = split_map(a.seed, a.nights, fr)

    manifest = []
    for i in range(a.nights):
        sub = os.path.join(a.out, split_of[i])
        os.makedirs(sub, exist_ok=True)
        opts = dict(max_shift_px=a.max_shift_px, lost_px=a.lost_px, plate_scale=a.plate_scale,
                    max_misalign_deg=a.max_misalign_deg, wind=a.wind, stars=a.stars,
                    stars_mean=a.stars_mean, stars_sigma=a.stars_sigma, latency=a.latency,
                    ref_frac=a.ref_frac, ref_spread=a.ref_spread)
        night, p = make_night(a.seed, i, opts, ref)
        path = os.path.join(sub, f"night_{i:04d}.npz")
        save_night(path, night, p)
        if a.preview:
            preview(night, p, path.replace(".npz", ".png"), a.latency)
        manifest.append({"night": i, "split": split_of[i], "file": path, "steps": len(night["t"]),
                         **{k: v for k, v in p.items() if not isinstance(v, list)}})
        print(f"[{i + 1}/{a.nights}] {split_of[i]:5s} {len(night['t'])} steps  "
              f"policy={p['policy']}  anchored={p['anchored']}")

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)


if __name__ == "__main__":
    main()
