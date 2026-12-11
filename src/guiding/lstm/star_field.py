"""
star_field.py - Generates the star field seen by the guiding camera, in Maxime's format.

This lets the simulator emit star lists instead of only the field displacement, so the
whole chain   stars -> reference_frame -> measurement -> LSTM   can be tested in daylight.

Noise model, two components (this is the part that matters):

  COMMON       all stars in the field jitter together, because they cross almost the same
               column of air. This part does NOT average away.
  INDEPENDENT  each star jitters on its own. This part averages away as 1/sqrt(N).

The common fraction is the most uncertain parameter in the whole simulator: it depends on
how wide the field is and on the turbulence. Here it is drawn between 0.40 and 0.85 per
night. If you measure the real value on a recording, narrow this range.

Centroid precision goes as  fwhm / (2.355 * SNR), and for photon noise SNR ~ sqrt(flux):
bright stars are centred better. The independent part is therefore scaled by 1/sqrt(flux),
which is what makes the flux-weighted mean optimal rather than merely reasonable.
"""
import numpy as np

FWHM_PER_SIGMA = 2.3548  # 2 * sqrt(2 ln 2)


def sample_field_params(rng: np.random.Generator, detected_mean: float = 18.0,
                        detected_sigma: float = 5.0, detected_min: int = 4) -> dict:
    """detected_mean / detected_sigma describe how many stars are DETECTED in a frame,
    which is what the averaging gain depends on. The field is populated with slightly
    more than that, because a fraction of the stars is missed in any given frame.

    The Gaussian is truncated at detected_min: a Gaussian with mean 18 and sigma 5 puts
    about 0.2% of its mass below 4 and some of it below zero, which has no meaning here.
    Below 3 matched stars the matching refuses to return a measurement at all.
    """
    drop = float(rng.uniform(0.0, 0.15))
    detected = float(rng.normal(detected_mean, detected_sigma))
    detected = max(detected, detected_min)
    return {
        "detected_mean": detected_mean,
        "detected_sigma": detected_sigma,
        "n_stars": int(round(detected / (1.0 - drop))),
        "width_px": 1280,
        "height_px": 960,
        "seeing_common_frac": float(rng.uniform(0.40, 0.85)),
        "drop_prob": drop,                              # star not detected in that frame
        "spurious_rate": float(rng.uniform(0.0, 2.0)),  # false detections per frame, on average
        "sat_amp": 60000.0,                             # saturation threshold, digital units
        "flux_log_mu": 9.0,
        "flux_log_sigma": 1.2,
    }


class StarField:
    """The star field of one night. The stars are fixed on the sky: what moves is the
    telescope, so at every frame they all translate by the same amount."""

    def __init__(self, p: dict, rng: np.random.Generator):
        n = p["n_stars"]
        self.p = p
        self.xy0 = np.column_stack([rng.uniform(40, p["width_px"] - 40, n),
                                    rng.uniform(40, p["height_px"] - 40, n)])
        self.flux = rng.lognormal(p["flux_log_mu"], p["flux_log_sigma"], n)
        # relative centroid precision: ~ 1/sqrt(flux), normalised on the median
        self.noise_scale = np.sqrt(np.median(self.flux) / self.flux)
        self.i_center = int(np.argmax(self.flux))  # the brightest acts as the "centre star"

    def render(self, offset_px, seeing_px: float, rng: np.random.Generator,
               rot_rad: float = 0.0) -> list[dict]:
        """Star list for one frame.

        offset_px : shift of the field with respect to frame 0, in pixels (dx, dy)
        seeing_px : sigma of the atmospheric jitter per star, in pixels
        rot_rad   : rotation of the field about its centre. A misaligned mount makes the
                    field turn slowly as well as drift, so the stars do NOT all share
                    exactly the same displacement. Small, but it is the reason the
                    matching reports a non-zero scatter even in perfect seeing.
        """
        p, n = self.p, len(self.xy0)
        f = p["seeing_common_frac"]
        common = rng.normal(0, seeing_px * np.sqrt(f), 2)
        indep = rng.normal(0, seeing_px * np.sqrt(1 - f), (n, 2)) * self.noise_scale[:, None]
        base = self.xy0
        if rot_rad:
            c0 = np.array([p["width_px"] / 2, p["height_px"] / 2])
            ca, sa = np.cos(rot_rad), np.sin(rot_rad)
            base = (base - c0) @ np.array([[ca, sa], [-sa, ca]]) + c0
        xy = base + np.asarray(offset_px) + common + indep

        fwhm = seeing_px * FWHM_PER_SIGMA * (1 + rng.normal(0, 0.05, n))
        sx = sy = fwhm / FWHM_PER_SIGMA
        ecc = 1 + np.abs(rng.normal(0, 0.04, n))        # stars are slightly elliptical
        amp = self.flux / (2 * np.pi * sx * sy * ecc)

        # Full truth of this frame, ALL stars including the ones the detector will miss.
        # Kept for anything that needs to draw the actual image (image_model.py); storing
        # it consumes no random numbers, so the dataset stays byte-for-byte identical.
        self.last_truth = {"xy": xy.copy(), "fwhm": fwhm.copy(), "ecc": ecc.copy(),
                           "flux": self.flux}

        keep = rng.random(n) >= p["drop_prob"]
        inside = ((xy[:, 0] > 0) & (xy[:, 0] < p["width_px"]) &
                  (xy[:, 1] > 0) & (xy[:, 1] < p["height_px"]))
        keep &= inside

        stars = []
        for i in np.where(keep)[0]:
            a, b = fwhm[i] * ecc[i], fwhm[i] / ecc[i]
            stars.append(dict(
                x=float(xy[i, 0]), y=float(xy[i, 1]),
                fwhm_a=float(a), fwhm_b=float(b),
                theta=float(rng.uniform(0, 180)),
                fwhm=float(fwhm[i]),
                amp=float(min(amp[i], p["sat_amp"])),
                flux=float(self.flux[i]),
            ))

        # false detections: cosmic rays, satellites, noise
        for _ in range(rng.poisson(p["spurious_rate"])):
            stars.append(dict(
                x=float(rng.uniform(0, p["width_px"])), y=float(rng.uniform(0, p["height_px"])),
                fwhm_a=float(rng.uniform(1.5, 8)), fwhm_b=float(rng.uniform(1.5, 8)),
                theta=float(rng.uniform(0, 180)), fwhm=float(rng.uniform(1.5, 8)),
                amp=float(rng.uniform(500, 5000)), flux=float(rng.lognormal(6, 1)),
            ))
        rng.shuffle(stars)
        return stars


def effective_noise_px(field: StarField, seeing_px: float) -> float:
    """Expected noise on the measured displacement, after averaging over all stars.
    Use it to check that the dataset is neither unrealistically clean nor too dirty."""
    f = field.p["seeing_common_frac"]
    n = len(field.xy0) * (1 - field.p["drop_prob"])
    return float(seeing_px * np.sqrt(f + (1 - f) / max(n, 1)))
