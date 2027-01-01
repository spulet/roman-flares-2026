"""Turn a stack of detector images into one brightness history per star.

A "section" is one field on one detector. Steps:
  1. line up every exposure with a reference star list (by sky position, so small pointing changes are fine)
  2. add a set of images together, find every star in the sum, and fix that star list
  3. measure every star in every image, one image at a time, so the number of images is not limited by memory
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, median_filter, uniform_filter
from scipy.spatial import cKDTree

from . import archive, marks
from .archive import SIZE as N
from .files import whole
from .kept import note

RADII = (1.8, 3.0)          # circle sizes, in pixels, in which light is added up
STACK = 34                  # images added together to find stars
BATCH = 120                 # images per saved file (about one day of the February survey)
MAX_ALIGN = 0.12            # an exposure whose typical position error exceeds this many pixels is not used
ABSENT = "not in the archive yet"
HANDS = 5 / 3               # helpers per processor thread while measuring, because they mostly wait for downloads


def poly(x, y, deg=3):
    x = np.asarray(x, "f8") / 2044 - 1
    y = np.asarray(y, "f8") / 2044 - 1
    return np.stack([x**i * y**j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def _fit(B, T, floor):
    w = np.ones(len(B), bool)
    for _ in range(4):
        c = np.linalg.lstsq(B[w], T[w], rcond=None)[0]
        e = np.hypot(*(T - B @ c).T)
        w = e < max(floor, 3 * np.median(e))
    return c, float(np.median(e))


def tangent(ra, dec, ra0, dec0):
    return np.c_[(np.asarray(ra) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec) - dec0] * 3600


def align(cat, ref, sky0):
    """Map from reference pixels to this exposure's pixels, by matching stars on the sky."""
    q, r = tangent(cat["ra_psf"], cat["dec_psf"], *sky0), ref["sky"]
    br = np.argsort(-cat["psf_flux"])[:2500]
    rb = cKDTree(r[np.argsort(-ref["flux"])[:6000]])
    near = rb.query_ball_point(q[br], 3.0)
    D = np.concatenate([rb.data[j] - q[a] for a, j in zip(br, near) if j] or [np.zeros((0, 2))])
    if len(D) < 50:
        raise ValueError("too few stars in common with the reference exposure")
    h, ex, ey = np.histogram2d(*D.T, bins=np.arange(-3, 3.01, .1))
    i = np.unravel_index(uniform_filter(h, 2).argmax(), h.shape)
    sh, t = np.array([ex[i[0]], ey[i[1]]]), cKDTree(r)
    for rad in (.2, .15, .06, .04):
        d, j = t.query(q + sh, distance_upper_bound=rad)
        g = np.isfinite(d)
        if g.sum() < 300:
            raise ValueError("could not line up this exposure")
        sh = sh + np.median(r[j[g]] - (q[g] + sh), 0)
    c, rms = _fit(poly(ref["x"][j[g]], ref["y"][j[g]]), np.c_[cat["x_psf"][g], cat["y_psf"][g]], .05)
    return c, rms, int(g.sum()), sh


# ---------- finding stars ----------

def find_stars(im, x0, y0, sigma=5):
    h = gaussian_filter(im, .8) - gaussian_filter(im, 2.0)
    noise = 1.4826 * np.median(np.abs(h - np.median(h)))
    yy, xx = np.where((h == maximum_filter(h, size=3)) & (h > sigma * noise))
    ok = (yy > 1) & (yy < im.shape[0] - 2) & (xx > 1) & (xx < im.shape[1] - 2)
    yy, xx = yy[ok], xx[ok]

    def peak(a, b, c):
        d = a - 2 * b + c
        return np.clip(np.where(d < 0, .5 * (a - c) / np.where(d < 0, d, 1), 0), -.5, .5)
    return np.c_[xx + peak(h[yy, xx - 1], h[yy, xx], h[yy, xx + 1]) + x0, yy + peak(h[yy - 1, xx], h[yy, xx], h[yy + 1, xx]) + y0], h[yy, xx] / noise


def _cut(im, x, y, half):
    ix, iy, d = np.round(x).astype(int), np.round(y).astype(int), np.arange(-half, half + 1)
    xx, yy = ix[:, None, None] + d[None, None, :], iy[:, None, None] + d[None, :, None]
    s = im[np.clip(yy, 0, im.shape[0] - 1), np.clip(xx, 0, im.shape[1] - 1)]
    return s, np.hypot(xx - x[:, None, None], yy - y[:, None, None])


def _stars_in_strip(a):
    """Stack one horizontal strip of the reference images and list the stars in it."""
    files, maps, y0, y1 = a
    top, bot = y0 - 10, y1 + 10
    gy, gx = np.mgrid[top:bot, 20:N - 20]
    B = poly(gx.ravel(), gy.ravel())
    st = []
    for f, c in zip(files, maps):
        im = np.load(f, mmap_mode="r")
        p = B @ c
        lo, hi = max(0, int(p[:, 1].min()) - 4), min(N, int(p[:, 1].max()) + 5)
        if hi - lo < 30:
            continue
        s = map_coordinates(np.array(im[lo:hi]), [p[:, 1] - lo, p[:, 0]], order=1, mode="constant", cval=np.nan)
        st.append(s.reshape(gx.shape).astype("f4"))
    st = np.stack(st)
    if not np.isfinite(st).all():
        med = lambda s: np.nan_to_num(np.nanmedian(s, 0))
    else:
        med = lambda s: np.median(s, 0)
    im = med(st)
    X, sn = find_stars(im, 20, top)
    ok = (X[:, 1] >= y0) & (X[:, 1] < y1)
    for i in (0, 1):        # a real star shows in both halves of the images
        ok &= np.isfinite(cKDTree(find_stars(med(st[i::2]), 20, top)[0]).query(X, distance_upper_bound=.7)[0])
    X, sn = X[ok], sn[ok]
    bg = np.zeros(len(X), "f4")
    for a_ in range(0, len(X), 4000):
        s, rr = _cut(im, X[a_:a_ + 4000, 0] - 20, X[a_:a_ + 4000, 1] - top, 9)
        bg[a_:a_ + 4000] = np.nanpercentile(np.where((rr > 6) & (rr < 9), s, np.nan).reshape(len(s), -1), 25, axis=1)
    return X, sn, bg


# ---------- measuring ----------

def photometry(d, sat, p, bg):
    """Light inside each circle for every star at pixel positions p."""
    out = np.full((len(RADII), len(p)), np.nan, "f4")
    s_ = np.zeros(len(p), bool)
    ok = np.where((p.min(1) > 5) & (p.max(1) < N - 6))[0]
    for a in range(0, len(ok), 6000):
        i = ok[a:a + 6000]
        s, rr = _cut(d, p[i, 0], p[i, 1], 5)
        for k, r in enumerate(RADII):
            out[k, i] = (s * np.clip(r + .5 - rr, 0, 1)).sum((1, 2)) - bg[i] * np.pi * r * r
        q = np.round(p[i]).astype(int)
        s_[i] = sat[q[:, 1], q[:, 0]]
    return out, s_


def _share(st):
    """Windows helpers start empty, so each is handed the star list once."""
    global _ST
    _ST = st


def _workers(n, st=None):
    """Helpers that raise an error if one of them dies (out of memory, say) instead of waiting for it forever."""
    if os.name == "nt":
        return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_share, initargs=(st,))
    return ProcessPoolExecutor(n, mp_context=mp.get_context("fork"))


class Section:
    """The working folder of one field on one detector. Every step can be stopped and started again."""

    def __init__(self, folder, program=None, field=None, detector=None, filt="f146"):
        self.dir = folder
        f = os.path.join(folder, "section.json")
        if os.path.exists(f):
            self.info = json.load(open(f))
        else:
            if program is None:
                raise FileNotFoundError(f"{folder} holds no section; run 'measure' first")
            os.makedirs(os.path.join(folder, "light"), exist_ok=True)
            os.makedirs(self.path("tmp"), exist_ok=True)
            self.info = dict(program=str(program), field=int(field), detector=detector, filter=filt)
            self._keep_info()

    def path(self, *a):
        """A file of this section. Working copies go to a faster disk if PLANETSEARCH_SCRATCH names one (`--scratch`)."""
        fast = os.environ.get("PLANETSEARCH_SCRATCH")
        if a[0] == "tmp" and fast:
            d = os.path.join(fast, os.path.basename(os.path.normpath(self.dir)))
            os.makedirs(d, exist_ok=True)
            return os.path.join(d, *a[1:])
        return os.path.join(self.dir, *a)

    def _keep_info(self):
        with whole(self.path("section.json")) as part, open(part, "w") as f:
            json.dump(self.info, f)
    @property
    def name(self): return f"{self.info['program']}_f{self.info['field']}_{self.info['detector']}"
    def keys(self, exposure): return archive.keys_for(self.info["program"], exposure, self.info["detector"], self.info["filter"])

    # step 1 and 2
    def build_star_list(self, e, procs, say=print):
        if os.path.exists(self.path("stars.npz")):
            return
        t0 = time.time()
        pick = e.sort_values("hours").reset_index(drop=True)
        self.info["center"] = [float(e.ra.median()), float(e.dec.median())]
        self._keep_info()
        if len(pick) > 1:       # the first image after a long pause has unsettled pointing
            pick = pick.iloc[1:]
        pick = pick.iloc[np.unique(np.linspace(0, len(pick) - 1, min(STACK, len(pick))).astype(int))]
        with ThreadPoolExecutor(8) as ex:
            cats = list(ex.map(lambda x: archive.read_list(self.keys(x)[1]), pick.exposure))
        r = cats[int(np.argmax([len(c["x_psf"]) for c in cats]))]
        sky0 = (float(np.median(r["ra_psf"])), float(np.median(r["dec_psf"])))
        ref = dict(x=r["x_psf"], y=r["y_psf"], flux=r["psf_flux"], aper=r["aper02_flux"], sky=tangent(r["ra_psf"], r["dec_psf"], *sky0))
        good, maps = [], []
        for x, c in zip(pick.exposure, cats):
            try:
                m, rms, n, _ = align(c, ref, sky0)
                if rms < MAX_ALIGN:
                    good.append(x), maps.append(m)
            except ValueError as err:
                say(f"  {x}: {err}")
        if len(good) < 6:
            raise RuntimeError("fewer than six exposures could be lined up")
        with _workers(procs) as p:
            files = list(p.map(_save_image, [(self.keys(x)[0], self.path("tmp", x)) for x in good]))
            say(f"  {len(files)} images read, {time.time() - t0:.0f} s")
            edge = np.linspace(24, N - 24, 13).astype(int)
            R = list(p.map(_stars_in_strip, [([f + ".npy" for f in files], maps, a, b) for a, b in zip(edge[:-1], edge[1:])]))
        X = np.concatenate([a[0] for a in R])
        bg = np.concatenate([a[2] for a in R])
        c, rms = _fit(poly(ref["x"], ref["y"], 4), ref["sky"], .01)
        sky = poly(*X.T, 4) @ c
        with whole(self.path("stars.npz")) as part:
            np.savez(part, X=X, sn=np.concatenate([a[1] for a in R]), bg=bg, sky0=sky0,
                     ra=sky0[0] + sky[:, 0] / 3600 / np.cos(np.radians(sky0[1])), dec=sky0[1] + sky[:, 1] / 3600,
                     **{"ref_" + k: v for k, v in ref.items()})
        say(f"  {len(X):,} stars found, {time.time() - t0:.0f} s; sky positions good to {rms * 1000:.0f} thousandths of an arcsecond")

    # step 3
    def measure(self, e, procs, say=print):
        e = e.sort_values("hours").reset_index(drop=True)
        c = self.info.get("center")
        if c and np.hypot((e.ra.median() - c[0]) * np.cos(np.radians(c[1])), e.dec.median() - c[1]) * 3600 > 120:
            raise RuntimeError(f"{self.dir} holds a different part of the sky; field numbers may have changed. Check `list` and use a new --out folder")
        done = self.frames()
        todo = e[~e.exposure.isin(done.exposure)] if len(done) else e
        n0 = max([int(f[:4]) + 1 for f in os.listdir(self.path("light")) if f.endswith(".npz") and ".part" not in f], default=0)
        global _ST
        _ST = dict(np.load(self.path("stars.npz")))
        for b, a in enumerate(range(0, len(todo), BATCH)):
            t0, q = time.time(), todo.iloc[a:a + BATCH]
            with _workers(min(max(1, int(procs * HANDS)), 60), _ST) as p:        # Windows allows 61
                R = list(p.map(_measure_one, [(self.keys(x), self.path("tmp", x)) for x in q.exposure]))
            here = [r["problem"] != ABSENT for r in R]
            if not all(here):
                say(f"  {here.count(False)} images are listed but not in the archive yet; the next run tries them again")
                q, R = q[here], [r for r, ok in zip(R, here) if ok]
                if not R:
                    continue
            row = q[["exposure", "time", "hours"]].copy()
            for k in ("problem", "rms", "matched", "dx", "dy"):
                row[k] = [r[k] for r in R]
            f = self.path("light", f"{n0 + b:04d}.npz")
            with whole(f[:-4] + ".csv") as part:         # the table first: a batch counts only once its .npz is there
                row.to_csv(part, index=False)
            marks.save(self, os.path.basename(f), np.stack([r["marked"] for r in R], 1), q.exposure.values)
            with whole(f) as part:
                np.savez(part, light=np.stack([r["light"] for r in R], 2), sat=np.packbits(np.stack([r["sat"] for r in R], 1), 1),
                         map=np.stack([r["map"] for r in R]), exposure=q.exposure.values.astype("U"))
            note(self.path("kept"), f[-8:-4], {r["image"]: r["layout"] for r in R if r["layout"]})
            for x in q.exposure:
                for s in (".npy", "_s.npy", "_b.npy"):
                    if os.path.exists(self.path("tmp", x + s)):
                        os.remove(self.path("tmp", x + s))
            say(f"  measured {a + len(q)} of {len(todo)} images, {time.time() - t0:.0f} s; not usable: {int((row.problem != '').sum())}")

    def frames(self):
        """One row per measured exposure."""
        f = sorted(x for x in os.listdir(self.path("light")) if x.endswith(".npz") and ".part" not in x)
        d = [pd.read_csv(self.path("light", x[:-4] + ".csv"), keep_default_na=False).assign(batch=x, col=lambda q: range(len(q))) for x in f]
        if not d:
            return pd.DataFrame(columns=["exposure"])
        d = pd.concat(d, ignore_index=True)
        t = pd.to_datetime(d.time, format="ISO8601")        # one clock for all batches, even if older images were added later
        return d.assign(hours=(t - t.min()).dt.total_seconds() / 3600)

    def light(self):
        """All measurements in time order: frames table, light [circle, star, frame], overexposed flags, reference-to-frame maps."""
        fr = self.frames()
        F, S, M = [], [], []
        for b, g in fr.groupby("batch", sort=False):
            z = np.load(self.path("light", b))
            F.append(z["light"]), M.append(z["map"]), S.append(np.unpackbits(z["sat"], 1, count=len(g)).astype(bool))
        o = np.argsort(fr.hours.astype(float).values, kind="stable")
        fr = fr.iloc[o].reset_index(drop=True)
        return fr, np.concatenate(F, 2)[:, :, o], np.concatenate(S, 1)[:, o], np.concatenate(M)[o]


def _save_image(a):
    key, f = a
    if not all(os.path.exists(f + x) for x in ("_b.npy", "_s.npy")):
        d, s, b = archive.read_image(key)
        for name, a in ((".npy", d), ("_b.npy", b), ("_s.npy", s)):
            with whole(f + name) as part:
                np.save(part, a)
    return f


def _measure_one(a):
    (kimg, kcat), f = a
    X, bg = _ST["X"], _ST["bg"]
    out = dict(problem="", rms=np.nan, matched=0, dx=np.nan, dy=np.nan, map=np.full((10, 2), np.nan),
               light=np.full((len(RADII), len(X)), np.nan, "f4"), sat=np.zeros(len(X), bool), marked=np.zeros(len(X), bool), layout={}, image=os.path.basename(kimg))
    try:
        ref = {k: _ST["ref_" + k] for k in ("x", "y", "flux", "sky")}
        c, out["rms"], out["matched"], sh = align(archive.read_list(kcat), ref, _ST["sky0"])
        out["map"], out["dx"], out["dy"] = c, sh[0], sh[1]
        if out["rms"] > MAX_ALIGN:
            out["problem"] = "poorly lined up"
            return out
        kept = all(os.path.exists(f + x) for x in ("_b.npy", "_s.npy"))
        d, s, b = [np.load(f + x) for x in (".npy", "_s.npy", "_b.npy")] if kept else archive.read_image(kimg, out["layout"])
        p = poly(*X.T) @ c
        out["light"], out["sat"] = photometry(d, s, p, bg)
        out["marked"] = marks.under(b, p)
    except archive.Missing:
        out["problem"] = ABSENT
    except ValueError as e:
        out["problem"] = str(e)[:80] or type(e).__name__
    return out
