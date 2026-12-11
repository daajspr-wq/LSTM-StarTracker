"""
image_model.py - Turns a simulated night into the images the guiding camera would record.

Two sources, kept separate on purpose:

  * HOW AN IMAGE LOOKS (sky background, noise, star profiles): Maxime's notebook
    (preprocessing/detection_etoiles_(2).ipynb). The three functions below are his, unchanged
    apart from translated comments. How an image is READ (detection, matching) is not copied
    here: the pipeline uses preprocessing/star_detection.py and star_matching.py directly.
  * HOW THE STARS MOVE from one second to the next (polar-misalignment drift, worm periodic
    error, field rotation, common and independent seeing jitter, the corrections sent and
    executed with backlash): synth_nights.py, the same code that produces the dataset.

The bridge is FrameRecorder: it is passed to synth_nights.make_night(on_frame=...), keeps the
full truth of the frames you ask for, and render_frame() then draws them with Maxime's model.
Recording consumes no random numbers, so the night is byte-for-byte the one in the dataset.

Two deliberate differences from the dataset, both reported where they apply:
  1. Star width. The dataset's fwhm column is tied to the centroid jitter and comes out at
     1-2 px, which is unrealistically sharp and below the 1.5 px floor of Maxime's detector.
     Images are drawn with the same per-star and per-frame variations, rescaled so that the
     night's median FWHM is `target_fwhm_px` (default 3.5 px, inside Maxime's 3-5 px range).
  2. Missed stars and false detections. In the dataset a missed star is simply absent from
     the list. In an image every star is drawn and it is the DETECTOR that misses the faint
     ones. The dataset's false detections become cosmic-ray hits, at the same rate.
"""
import numpy as np

import _paths  # noqa: F401  (lstm/ on the path: the simulator)

SATURATION_ADU = 65535


# ======================================================================================
# Maxime's image model
# ======================================================================================
def generate_noisy_background(shape=(512, 512), sky_level=200.0, gradient=40.0,
                              vignetting=0.15, read_noise=5.0, rng=None):
    """Noisy sky background in ADU: sky + diagonal gradient (light pollution) + vignetting,
    then photon (Poisson) noise and read (Gaussian) noise."""
    rng = rng or np.random.default_rng()
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    grad = gradient * (x / nx + y / ny) / 2
    r2 = ((x - nx / 2) ** 2 + (y - ny / 2) ** 2) / ((nx / 2) ** 2 + (ny / 2) ** 2)
    vig = 1 - vignetting * r2
    clean_sky = (sky_level + grad) * vig
    return rng.poisson(clean_sky).astype(float) + rng.normal(0, read_noise, size=shape)


def draw_star(img, x0, y0, flux, fwhm, e, theta, rng=None):
    """Adds an elliptical Gaussian star (with its own photon noise) to img, in place."""
    rng = rng or np.random.default_rng()
    ny, nx = img.shape
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    sx, sy = sigma * (1 + e), sigma * (1 - e)
    half = int(np.ceil(6 * sx))
    xi0, xi1 = int(max(0, x0 - half)), int(min(nx, x0 + half + 1))
    yi0, yi1 = int(max(0, y0 - half)), int(min(ny, y0 + half + 1))
    if xi0 >= xi1 or yi0 >= yi1:
        return
    yy, xx = np.mgrid[yi0:yi1, xi0:xi1]
    dx, dy = xx - x0, yy - y0
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)
    profile = np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
    stamp = flux * profile / profile.sum()
    img[yi0:yi1, xi0:xi1] += rng.poisson(np.clip(stamp, 0, None))


def stretch(img, lo_pct=1, hi_pct=99.7):
    """asinh stretch between percentiles, like an astrophotography auto-stretch."""
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    norm = np.clip((img - lo) / (hi - lo), 0, 1)
    return np.arcsinh(10 * norm) / np.arcsinh(10)


# ======================================================================================
# The bridge with the simulator
# ======================================================================================
class FrameRecorder:
    """Pass as make_night(on_frame=recorder). Keeps the full truth of the frames in `frames`
    (a set of frame indices, or None for every frame). Draws no random numbers."""

    def __init__(self, frames=None):
        self.frames = None if frames is None else set(frames)
        self.rec = {}
        self.fwhm0 = None

    def __call__(self, i, t, stars, truth, e_true_px):
        if self.fwhm0 is None:                       # frame 0: the night's reference width
            self.fwhm0 = float(np.median(truth["fwhm"]))
        if self.frames is not None and i not in self.frames:
            return
        self.rec[i] = {"t": float(t), "xy": truth["xy"].copy(), "fwhm": truth["fwhm"].copy(),
                       "ecc": truth["ecc"].copy(), "flux": truth["flux"],
                       "e_true": np.asarray(e_true_px, float), "n_listed": len(stars)}


class NightCamera:
    """Draws recorded frames with Maxime's image model.

    target_fwhm_px : the night's median FWHM in the images (see note 1 at the top).
    cosmic_rate    : cosmic-ray hits per frame, the dataset's false-detection rate.
    Per-star PSF orientation is fixed for the night, as optics and tracking make it.
    """

    def __init__(self, recorder, n_stars, shape=(960, 1280), target_fwhm_px=3.5,
                 cosmic_rate=1.0, seed=0, background=None):
        self.r = recorder
        self.shape = shape
        self.scale = target_fwhm_px / recorder.fwhm0
        self.cosmic_rate = cosmic_rate
        self.rng = np.random.default_rng(seed)           # separate from the simulator's
        self.theta = self.rng.uniform(0, np.pi, n_stars)
        self.bg_kw = background or {}

    def render(self, i):
        f = self.r.rec[i]
        img = generate_noisy_background(self.shape, rng=self.rng, **self.bg_kw)
        ecc2 = f["ecc"] ** 2
        e = (ecc2 - 1) / (ecc2 + 1)                      # axis ratio -> Maxime's e
        for (x, y), flux, fwhm, ee, th in zip(f["xy"], f["flux"], f["fwhm"], e, self.theta):
            draw_star(img, x, y, flux, fwhm * self.scale, ee, th, self.rng)
        for _ in range(self.rng.poisson(self.cosmic_rate)):          # cosmic rays
            y0, x0 = self.rng.integers(0, self.shape[0]), self.rng.integers(0, self.shape[1])
            length = self.rng.integers(1, 4)
            ang = self.rng.uniform(0, np.pi)
            for k in range(length):
                yy = int(np.clip(y0 + k * np.sin(ang), 0, self.shape[0] - 1))
                xx = int(np.clip(x0 + k * np.cos(ang), 0, self.shape[1] - 1))
                img[yy, xx] += self.rng.uniform(800, 5000)
        return np.clip(img, 0, SATURATION_ADU)

