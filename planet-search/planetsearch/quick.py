"""The quick daily check: only the newest pictures of one section, for clear dips, and for dips that were expected.

It is a first look, not a search. It covers about a day and a half, does not go back to the images and does not look
stars up in catalogs. Its finds count for nothing until the weekly full search confirms them."""
import json
import os
import shutil

import numpy as np
import pandas as pd

from . import season
from .files import whole

WINDOW = 30.                # hours looked at: one day, and enough of the day before to see a dip that began then
STRENGTH = 10.              # stricter than the full search's 7.5, because nothing is checked in the images
DEPTH = .01                 # magnitudes, about 1%
FAINTEST = 20.
FEWEST = 40                 # images needed for a look
CLEAR = 4.                  # strength at which an expected dip counts as seen


class Recent:
    """A section that only knows its newest batches of images."""

    def __init__(self, section, window=WINDOW):
        self.section, self.name, self.info = section, section.name, section.info
        fr = section.frames()
        if len(fr):
            last = fr.hours.max()
            new = fr.groupby("batch").hours.max()
            fr = fr[fr.batch.isin(new.index[new > last - window])].reset_index(drop=True)
        self._frames = fr
        shutil.rmtree(self.path("tmp"), ignore_errors=True)      # only ever holds this check's own working copies
        os.makedirs(self.path("tmp"), exist_ok=True)

    def frames(self): return self._frames.copy()

    def path(self, *a):
        return self.section.path("tmp", "quick", *a[1:]) if a[0] == "tmp" else self.section.path(*a)


def expected(H, known, X, first):
    """Did the repeating candidates dip again when they should have? known: the section's candidates, X: star positions their numbers refer to."""
    from scipy.spatial import cKDTree
    out = []
    if not len(known):
        return out
    d, i = cKDTree(H.X).query(X[known.star.values.astype(int)], distance_upper_bound=.05)
    for (_, r), dist, k in zip(known.iterrows(), d, i):
        if not np.isfinite(dist):
            continue
        t0 = (pd.Timestamp(r.middle_utc) - first).total_seconds() / 3600
        cycle = float(r.cycle_days) * 24
        y = H.block(np.array([k]))[0].astype("f8")
        noise = float(season._noise(y[None], H.hours)[0])
        for n in range(int(np.ceil(-t0 / cycle)), int((H.hours[-1] - t0) // cycle) + 1):
            x = np.abs(H.hours - t0 - n * cycle)
            a, b = np.isfinite(y) & (x <= r.length_hours * .4), np.isfinite(y) & (x > .65 * r.length_hours) & (x < max(2.5 * r.length_hours, .5 * r.length_hours + 2))
            if n == 0 or a.sum() < 3 or b.sum() < 4:
                continue
            depth = y[a].mean() - y[b].mean()
            s = depth / (noise * np.sqrt(1 / a.sum() + 1 / b.sum()))
            listed = -2.5 * np.log10(1 - r.depth_pct / 100)
            weak = listed / (noise * np.sqrt(1 / a.sum() + 1 / b.sum())) < CLEAR       # too shallow to see in one pass: no answer either way
            result = "seen again" if s >= CLEAR and depth > .4 * listed else "too shallow to tell" if weak else "not seen" if depth < .4 * listed else "unclear"
            out.append(dict(name=r["name"], ra=r.ra, dec=r.dec, when_utc=(first + pd.Timedelta(hours=t0 + n * cycle)).strftime("%Y-%m-%d %H:%M"),
                            expected_pct=r.depth_pct, measured_pct=round((1 - 10**(-.4 * depth)) * 100, 2), result=result))
    return out


def look(section, say=print, window=WINDOW):
    """Look at the newest images of one measured section. Writes and returns `quick.json`."""
    R = Recent(section, window)
    fr = R.frames()
    out = dict(section=section.name, images=len(fr), dips=[], upside_down=0, expected=[], note="")
    try:
        if len(fr) < FEWEST or np.ptp(fr.hours.values.astype(float)) < 6:
            out["note"] = "too few new images for a quick look"
            return _keep(section, out)
        H = season.Histories(R, say)
        first = pd.Timestamp(H.frames.time.iloc[0])
        out.update(from_utc=str(first), to_utc=str(pd.Timestamp(H.frames.time.iloc[-1])))
        for flip in (False, True):
            A, _, q = season.run(H, flip=flip, faintest=FAINTEST, single=STRENGTH, repeat=1e9)
            if len(A):
                A = season.mark_shared(A, hours=H.hours)
                A = A[(A.d >= DEPTH) & ~season.from_camera(A.same_time, A.luck)]
                A = A[[not season.flickers(H.block(np.array([r.star]))[0] * (-1 if flip else 1), H.hours, r) for r in A.itertuples()]]
            if flip:
                out["upside_down"] = len(A)
                continue
            out["searched"] = q["searched"]
            for r in A.sort_values("strength", ascending=False).itertuples() if len(A) else []:
                out["dips"].append(dict(ra=round(float(H.ra[r.star]), 6), dec=round(float(H.dec[r.star]), 6), mag=round(float(H.mag[r.star]), 2), depth_pct=round((1 - 10**(-.4 * r.d)) * 100, 2),
                                        strength=round(r.strength, 1), length_hours=round(r.length, 2), when_utc=(first + pd.Timedelta(hours=r.middle)).strftime("%Y-%m-%d %H:%M"),
                                        whole_dip_seen=bool(r.middle - .65 * r.length > 0 and r.middle + .65 * r.length < H.hours[-1])))
        c = section.path("candidates.csv")
        if os.path.exists(c) and os.path.exists(section.path("searched.npz")):
            c = pd.read_csv(c)
            c = c[(c.kind == "dip") & c.verdict.astype(str).str[0].isin(list("123")) & c.cycle_days.notna()] if len(c) else c
            out["expected"] = expected(H, c, np.load(section.path("searched.npz"))["X"], first)
        del H
        return _keep(section, out)
    finally:
        shutil.rmtree(R.path("tmp"), ignore_errors=True)


def _keep(section, out):
    with whole(section.path("quick.json")) as part, open(part, "w") as f:
        json.dump(out, f, indent=1)
    return out
