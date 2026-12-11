"""
reference_frame.py - From Maxime's star lists to the measurement the LSTM needs.

For every frame Maxime gives us a list of stars with ABSOLUTE pixel positions:
    dict(x, y, fwhm_a, fwhm_b, theta, fwhm, amp, flux)
and a match between CONSECUTIVE frames (k-1 with k-2).

The problem: chaining frame-to-frame displacements accumulates error like a random walk,
and a single lost frame breaks the chain permanently. What the LSTM needs instead is the
position relative to a FIXED REFERENCE, the first frame of the session.

This module solves it without asking Maxime for anything extra, because absolute positions
are enough: every frame is matched against the stars of the reference frame.

Usage:
    ref = ReferenceFrame(stars_frame_0)
    offset = ref.offset_of(stars_frame_k)      # -> Offset(dx, dy, ...)

Used both by the data generator and by the guider at run time: it must be the SAME code,
otherwise the network is trained on windows different from the ones it will receive at
night. That mistake produces no error message, only worse results.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Offset:
    """Global shift of the field with respect to the reference frame, in pixels."""
    dx: float            # robust median, the main signal
    dy: float
    dx_w: float          # flux-weighted mean: bright stars have better centroids
    dy_w: float
    n_matched: int       # how many stars were matched
    scatter_px: float    # spread between stars: high means bad seeing or bad matching
    fwhm_median: float   # typical star width: a direct measure of the seeing
    valid: bool          # False if too few stars were matched


def _as_arrays(stars):
    xy = np.array([[s["x"], s["y"]] for s in stars], float)
    flux = np.array([s.get("flux", 1.0) for s in stars], float)
    fwhm = np.array([s.get("fwhm", np.nan) for s in stars], float)
    return xy, flux, fwhm


class ReferenceFrame:
    """The first frame of the session. Every later measurement refers to this one."""

    def __init__(self, stars, min_matched: int = 3):
        self.xy, self.flux, self.fwhm = _as_arrays(stars)
        self.min_matched = min_matched
        self._prior = np.zeros(2)   # last known shift: makes matching faster and safer

    def _match(self, xy, prior, tol_px):
        """One nearest-neighbour pass around a given prior shift.
        Returns (keep, j) or None if too few stars matched."""
        d = xy[:, None, :] - (self.xy[None, :, :] + prior)   # (n_now, n_ref, 2)
        dist = np.hypot(d[:, :, 0], d[:, :, 1])
        j = np.argmin(dist, axis=1)                          # nearest reference star
        ok = dist[np.arange(len(xy)), j] < tol_px

        # drop duplicate matches: two stars cannot point at the same reference
        seen, keep = {}, np.zeros(len(xy), bool)
        for i in np.where(ok)[0]:
            if j[i] not in seen or dist[i, j[i]] < dist[seen[j[i]], j[i]]:
                if j[i] in seen:
                    keep[seen[j[i]]] = False
                seen[j[i]] = i
                keep[i] = True
        return (keep, j) if keep.sum() >= self.min_matched else None

    def reacquire(self, xy, max_search_px: float = 400.0, bin_px: float = 2.0):
        """Find the shift from scratch, without trusting the last known one.

        Every current star is paired with every reference star, the displacement vectors
        are voted into bins, and the fullest bin wins: the true shift is the only one that
        many pairs agree on. Needed because a single bad frame would otherwise leave the
        stored prior wrong forever, and from then on nothing would ever match again.
        """
        d = xy[:, None, :] - self.xy[None, :, :]
        m = np.hypot(d[:, :, 0], d[:, :, 1]) < max_search_px
        if m.sum() < self.min_matched:
            return None
        v = d[m]
        key = np.round(v / bin_px).astype(int)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        k = int(np.argmax(cnt))
        if cnt[k] < self.min_matched:
            return None
        return v[inv == k].mean(axis=0)

    def offset_of(self, stars, tol_px: float = 5.0) -> Offset:
        """Shift of the field with respect to the reference.

        tol_px: how far a star may sit from its counterpart once the known shift has been
                removed. Smaller means fewer wrong matches.
        """
        if len(stars) == 0 or len(self.xy) == 0:
            return Offset(np.nan, np.nan, np.nan, np.nan, 0, np.nan, np.nan, False)

        xy, flux, fwhm = _as_arrays(stars)

        res = self._match(xy, self._prior, tol_px)
        if res is None:                       # the stored shift is no longer usable
            prior0 = self.reacquire(xy)
            res = None if prior0 is None else self._match(xy, prior0, tol_px)
        if res is None:
            return Offset(np.nan, np.nan, np.nan, np.nan, 0,
                          np.nan, float(np.median(fwhm)) if len(fwhm) else np.nan, False)

        keep, j = res
        prior = np.median(xy[keep] - self.xy[j[keep]], axis=0)
        res = self._match(xy, prior, tol_px) or res      # one refinement pass
        keep, j = res
        disp = xy[keep] - self.xy[j[keep]]
        prior = np.median(disp, axis=0)

        w = flux[keep]
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
        self._prior = prior

        resid = disp - prior
        scatter = float(1.4826 * np.median(np.hypot(resid[:, 0], resid[:, 1])))
        return Offset(dx=float(prior[0]), dy=float(prior[1]),
                      dx_w=float(np.sum(w * disp[:, 0])), dy_w=float(np.sum(w * disp[:, 1])),
                      n_matched=int(keep.sum()), scatter_px=scatter,
                      fwhm_median=float(np.median(fwhm[keep])), valid=True)


# --------------------------------------------------------------------------------------
# Self-test: recover a known shift from noisy, incomplete star lists
# --------------------------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    n = 40
    base = np.column_stack([rng.uniform(0, 1280, n), rng.uniform(0, 960, n)])
    flux = rng.lognormal(8, 1, n)
    ref_stars = [dict(x=p[0], y=p[1], flux=f, fwhm=3.2) for p, f in zip(base, flux)]
    ref = ReferenceFrame(ref_stars)

    print(f"{'true dx,dy':>16s}  {'estimated':>16s}  {'matched':>9s} {'scatter':>8s}")
    true = np.zeros(2)
    for step in range(5):
        true = true + np.array([-0.5, 0.22])                   # progressive drift
        moved = base + true + rng.normal(0, 0.3, base.shape)   # plus seeing
        keep = rng.random(n) > 0.12                            # some stars not detected
        stars = [dict(x=p[0], y=p[1], flux=f, fwhm=3.2 + rng.normal(0, 0.2))
                 for p, f, k in zip(moved, flux, keep) if k]
        for _ in range(3):                                     # a few false detections
            stars.append(dict(x=rng.uniform(0, 1280), y=rng.uniform(0, 960),
                              flux=rng.lognormal(6, 1), fwhm=4.0))
        o = ref.offset_of(stars)
        print(f"{true[0]:7.3f},{true[1]:7.3f}  {o.dx:7.3f},{o.dy:7.3f}  "
              f"{o.n_matched:9d} {o.scatter_px:8.3f}")


if __name__ == "__main__":
    _demo()
