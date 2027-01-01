"""Asteroids in the same images: whatever moves against the stars.

  1. find    images taken at the same camera position are compared with their middle image. Stars vanish, and anything
             that moves is left as a short trail
  2. link    trails that line up over many images become one path
  3. name    paths are compared with every orbit in the Minor Planet Center's catalog
The same search for objects moving the opposite way, where nothing real is expected, shows how many paths are false.
Works on a section folder that `measure` has already filled, and never changes what the planet search uses."""
import gzip
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numba
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import archive
from .archive import SIZE as N
from .files import keep as keep_file
from .measure import Section, poly

UNIT = .11                  # arcsec: the flat sky map used here counts in units of about one pixel
SET = 5                     # images compared with each other at a time
NEAR = .6                   # pixels: how closely the camera must have returned to the same position
DEEP = 5.                   # strength a trail needs in one image
MOST = 5000                 # trails kept per image, strongest first
STILL = 1.                  # pixels: two trails this close in two images did not move, so it is a star that was not removed well
WINDOW = 5                  # images in a row searched for a short straight run first
SLOWEST = 1.5               # arcsec per hour: anything slower cannot be told from a badly removed star
REACH = 6.                  # hours a path may extend to each side of its middle
SCATTER = .95               # units: largest typical distance of trails from their path
ZERO = 26.73                # brightness that gives one count per second (AB magnitude)
CROWD = 20                  # trails within 40 pixels of each other; more than this is glare
CUT = 11                    # half width of the small pictures kept of every trail
SAME = 15.                  # arcsec: a catalog object this close, moving alike, is taken to be the same one. Up to 60 it is only "possible"
BLOCK = 48                  # hours of images handled with one set of orbits; how asteroids move changes slowly
KEEP_PICTURES = 1.5         # days
CATALOG = "https://www.minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz"
AU, DAY = 149597870.7, 86400.
TT = 69.184 / DAY           # from clock time (UTC) to the time scale of orbits


# ---------- the catalog ----------

def _packed_date(s):
    c = lambda q: int(q) if q.isdigit() else ord(q) - 55
    return (pd.Timestamp((ord(s[0]) - 55) * 100 + int(s[1:3]), c(s[3]), c(s[4])) - pd.Timestamp("1858-11-17")).days


def read_catalog(path):
    """Orbits from the Minor Planet Center's file, as arrays."""
    with gzip.open(path, "rt", encoding="latin1") as f:
        L = f.read().split("\n")
    first = next(i for i, l in enumerate(L[:100]) if l.startswith("-----")) + 1
    L = [l for l in L[first:] if len(l) > 160]

    def col(a, b):
        return pd.to_numeric(pd.Series([l[a:b] for l in L]).str.strip(), errors="coerce").values
    ep = np.array([l[20:25] for l in L])
    days = {s: _packed_date(s) for s in np.unique(ep)}
    k = dict(H=col(8, 13), M=col(26, 35), w=col(37, 46), O=col(48, 57), i=col(59, 68), e=col(70, 79), a=col(92, 103), seen=col(123, 126),
             epoch=np.array([days[s] for s in ep], float), name=np.array([l[166:194].strip() or l[:7].strip() for l in L]))
    ok = np.isfinite(k["M"] + k["w"] + k["O"] + k["i"] + k["e"] + k["a"]) & (k["e"] < 1)
    if ok.sum() < 500000:
        raise ValueError("the asteroid catalog looks incomplete or its format has changed")
    return {n: v[ok] for n, v in k.items()}


def fetch_catalog(folder, max_age_days=7, say=print):
    """The orbit file as arrays, downloaded again once a week. An older copy is used if the site cannot be reached."""
    f = os.path.join(folder, "orbits.npz")
    if not os.path.exists(f) or time.time() - os.path.getmtime(f) > max_age_days * DAY:
        try:
            with urllib.request.urlopen(CATALOG, timeout=300) as r, open(f + ".gz", "wb") as w:
                while b := r.read(1 << 20):
                    w.write(b)
            np.savez(f + ".part.npz", **read_catalog(f + ".gz"))
            keep_file(f + ".part.npz", f)
            os.remove(f + ".gz")
        except Exception as x:
            if not os.path.exists(f):
                raise
            say(f"the asteroid catalog could not be renewed ({x}); using the copy from {time.ctime(os.path.getmtime(f))}")
    return f


class Orbits:
    """Positions from catalog orbits, ignoring the pull of the planets: good to a few arcsec within months of the catalog's date."""

    def __init__(self, k):
        self.k = k = {n: np.asarray(v) for n, v in k.items()}
        w, O, i, ec = np.radians(k["w"]), np.radians(k["O"]), np.radians(k["i"]), np.radians(23.43929111)
        R = np.array([[1, 0, 0], [0, np.cos(ec), np.sin(ec)], [0, -np.sin(ec), np.cos(ec)]])
        cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(O), np.sin(O), np.cos(i), np.sin(i)
        self.P = np.stack([cw * cO - sw * sO * ci, cw * sO + sw * cO * ci, sw * si], 1) @ R
        self.Q = np.stack([-sw * cO - cw * sO * ci, -sw * sO + cw * cO * ci, cw * si], 1) @ R

    def cut(self, keep): return Orbits({n: v[keep] for n, v in self.k.items()})

    def place(self, t):
        a, e = self.k["a"], self.k["e"]
        m = np.mod(np.radians(self.k["M"]) + .01720209895 / a**1.5 * (t - self.k["epoch"]) + np.pi, 2 * np.pi) - np.pi
        E = m + e * np.sin(m)
        for _ in range(12):
            E -= (E - e * np.sin(E) - m) / (1 - e * np.cos(E))
        return a[:, None] * ((np.cos(E) - e)[:, None] * self.P + (np.sqrt(1 - e**2) * np.sin(E))[:, None] * self.Q)

    def sky(self, t, seen_from):
        """ra, dec, and expected visible brightness at time t from a point given relative to the Sun."""
        d = np.linalg.norm(self.place(t) - seen_from, axis=1)
        X = self.place(t - d * .0057755183)
        D = X - seen_from
        d = np.linalg.norm(D, axis=1)
        return np.degrees(np.arctan2(D[:, 1], D[:, 0])) % 360, np.degrees(np.arcsin(D[:, 2] / d)), self.k["H"] + 5 * np.log10(d * np.linalg.norm(X, axis=1)) + 1


def telescope(key):
    """Middle of the exposure (days, TDB), and Roman's place relative to the Sun (au) and speed (au per day), from the image file itself."""
    import erfa
    head = archive.read_range(key, 0, 300000)
    head = head[:head.find(b"\n...")].decode("utf8", "replace")
    i = head.find("ephemeris:")
    v = {k: float(x) for k, x in re.findall(r"\b(spatial_[xyz]|velocity_[xyz]|time): ([-\d.eE+]+)", head[i:i + 600])} if i >= 0 else {}
    start = re.search(r"\bstart_time: (?:![^\s]+ )?['\"]?([\dT:. -]+)", head)
    if len(v) < 7 or not start:
        raise ValueError("the image does not say where the telescope was; the archive's format may have changed")
    long = re.search(r"\beffective_exposure_time: ([\d.]+)", head)
    t = (pd.Timestamp(start[1].strip()) - pd.Timestamp("1858-11-17")).total_seconds() / DAY + (float(long[1]) if long else 66.4) / 2 / DAY
    s = (t - v["time"]) * DAY
    p = np.array([v["spatial_" + c] + v["velocity_" + c] * s for c in "xyz"]) / AU
    sun = erfa.epv00(2400000.5, t + TT)         # Earth from the Sun, Earth from the center of mass
    return t + TT, p - (np.array(sun[1]["p"]) - np.array(sun[0]["p"])), np.array([v["velocity_" + c] for c in "xyz"]) * DAY / AU


def motions(orbits, t, at, speed, dec):
    """How catalog objects move as seen from the telescope (arcsec per hour, east and north), and how bright they are."""
    a, b, v = orbits.sky(t, at)
    a2, b2, _ = orbits.sky(t + 1 / 24, at + speed / 24)
    return np.c_[(a2 - a) * np.cos(np.radians(dec)), b2 - b] * 3600, v


class Allowed:
    """Which motions count: those of catalog objects in the same direction on the same day. sign=-1 turns them around."""

    def __init__(self, v):
        r = np.linalg.norm(v, axis=1)
        self.v = v = v[(r > SLOWEST) & (r < np.quantile(r, .99))]       # the few that race past Earth would let in too much
        self.t = cKDTree(v / (4 + .12 * np.linalg.norm(v, axis=1))[:, None])
        self.fast = np.linalg.norm(v, axis=1).max() * 1.15 + 4

    def _in(self, v):
        d, _ = self.t.query(v / (4 + .12 * np.linalg.norm(v, axis=1))[:, None], distance_upper_bound=1.)
        return np.isfinite(d) & (np.linalg.norm(v, axis=1) > SLOWEST)

    def __call__(self, v, sign=1):
        """v in sky units per hour"""
        v = np.atleast_2d(v) * UNIT
        return self._in(v) if sign > 0 else self._in(-v) & ~self._in(v)


# ---------- 1. trails in one image ----------

def trail(vx, vy):
    """A star image spread along the way covered in one exposure (pixels)."""
    y, x = np.mgrid[-10:11, -10:11]
    k = sum(np.exp(-((x - vx * s)**2 + (y - vy * s)**2) / (2 * .62**2)) for s in np.linspace(-.5, .5, 41))
    return (k / k.sum()).astype("f4")


def middle(D):
    """Median of 2 to 5 images, much quicker than numpy's."""
    lo, hi = np.minimum, np.maximum
    if len(D) == 3:
        a, b, c = D
        return hi(lo(a, b), lo(hi(a, b), c))
    if len(D) == 4:
        a, b, c, d = D
        return .5 * (hi(lo(a, b), lo(c, d)) + lo(hi(a, b), hi(c, d)))
    if len(D) == 5:
        a, b, c, d, e = D
        f, g = hi(lo(a, b), lo(c, d)), lo(hi(a, b), hi(c, d))
        return hi(lo(e, f), lo(hi(e, f), g))
    return np.median(D, 0)


@numba.njit(cache=True)
def _read(x, y, table):
    """np.interp for one number."""
    if x <= table[0]:
        return y[0]
    k = np.searchsorted(table, x)
    if k >= len(table):
        return y[-1]
    return y[k - 1] + (y[k] - y[k - 1]) * (x - table[k - 1]) / (table[k] - table[k - 1])


@numba.njit(cache=True)
def _trust(low, steep, bad, x1, y1, x2, y2):
    """1 / variance of every pixel; zero where it should not be used."""
    out = np.zeros(low.shape, np.float32)
    for i in range(low.shape[0]):
        for j in range(low.shape[1]):
            if bad[i, j] or low[i, j] > 8000:
                continue
            s = _read(max(low[i, j], 1.), y1, x1)
            s *= max(_read(steep[i, j] / s, y2, x2), .8)
            out[i, j] = 1 / (s * s)
    return out


@numba.njit(cache=True)
def _keep_best(a, b, j, best, light, shape):
    """Strength of trail shape j at every pixel, kept where it beats the shapes before it."""
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            if b[y, x] > 1e-12:
                c = a[y, x] / np.sqrt(b[y, x])
                if j == 0 or c > best[y, x]:
                    best[y, x], light[y, x], shape[y, x] = c, a[y, x] / b[y, x], j


def _curve(x, y, bins):
    """Typical size of y at each level of x."""
    e = np.quantile(x, np.linspace(0, 1, bins + 1))
    return .5 * (e[1:] + e[:-1]), np.array([1.4826 * np.median(y[(x >= a) & (x <= b)]) for a, b in zip(e[:-1], e[1:])])


def difference(D, Q, i, T):
    """Image i minus the middle image, and how far each pixel can be trusted (1 / variance)."""
    if len(D) < 3:
        T = D[1 - i]
    d = D[i] - T
    # the camera never returns to quite the same place, and focus breathes: fit and remove both, tile by tile
    gx, gy, h = cv2.Sobel(T, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(T, cv2.CV_32F, 0, 1, ksize=3) / 8, cv2.Laplacian(T, cv2.CV_32F)
    use, S = (T < 6000) & (T > -50) & ~Q[i], N // 4
    for a in range(0, N, S):
        for b in range(0, N, S):
            t = (slice(a, a + S), slice(b, b + S))
            m = np.flatnonzero(use[t])
            if len(m) < 1000:
                continue
            m = m[np.random.default_rng(1).integers(0, len(m), min(len(m), 60000))]
            B, y = np.stack([x[t].ravel()[m] for x in (gx, gy, T, h)], 1), d[t].ravel()[m]
            w = 1 / (25 + np.clip(B[:, 2], 0, None) + .001 * (B[:, 0]**2 + B[:, 1]**2))
            k = np.ones(len(y), bool)
            for _ in range(2):
                A = B[k] * w[k, None]
                c = np.linalg.solve(A.T @ B[k] + 1e-6 * np.eye(4), A.T @ y[k]).astype("f4")
                r = (y - B @ c) * np.sqrt(w)
                k = abs(r) < 5 * 1.4826 * np.median(abs(r))
            d[t] -= c[0] * gx[t] + c[1] * gy[t] + c[2] * T[t] + c[3] * h[t]
    low = np.minimum(T, D[i]) if len(D) < 3 else T
    d -= cv2.resize(cv2.medianBlur(cv2.resize(np.clip(d, -50, 50), (511, 511), interpolation=cv2.INTER_AREA), 5), (N, N))
    # noise, learned from the image: it grows with brightness, and again where brightness changes steeply
    box = np.ones((3, 3), "u1")
    g = cv2.dilate(low, box) - cv2.erode(low, box)
    s = np.random.default_rng(0).integers(0, d.size, 400000)
    a, b, c = np.clip(low.ravel()[s], 1, None), g.ravel()[s], np.abs(d.ravel()[s])
    x1, y1 = _curve(a, c, 24)
    n0 = np.interp(a, x1, y1)
    x2, y2 = _curve(b / n0, c / n0, 14)
    return d.astype("f4"), _trust(low, g, Q[i], x1, y1, x2, y2)


def find_trails(d, w, K):
    """x, y, strength, light and trail shape of everything that looks like one of the trails K."""
    dw, best, light, shape = d * w, np.zeros(d.shape, "f4"), np.zeros(d.shape, "f4"), np.zeros(d.shape, "u1")
    for j, k in enumerate(K):
        _keep_best(cv2.filter2D(dw, -1, k[::-1, ::-1]), cv2.filter2D(w, -1, (k * k)[::-1, ::-1]), j, best, light, shape)
    y, x = np.where((best > DEEP) & (best == cv2.dilate(best, np.ones((7, 7), "u1"))))
    ok = (x > 12) & (x < N - 13) & (y > 12) & (y < N - 13)
    y, x = y[ok], x[ok]
    if not len(x):
        return np.zeros((0, 5))
    s = np.argsort(-best[y, x], kind="stable")[:10 * MOST]
    y, x = y[s], x[s]
    j = np.arange(-2, 3)
    p = np.clip(best[y[:, None, None] + j[None, :, None], x[:, None, None] + j[None, None, :]], 0, None)**2
    t = p.sum((1, 2))
    return np.c_[x + (p.sum(1) @ j) / t, y + (p.sum(2) @ j) / t, best[y, x], light[y, x], shape[y, x]]


def block(time):
    """Which two-day block a time falls in; blocks change at noon."""
    return np.floor(((pd.to_datetime(time) - pd.Timestamp("2026-01-01T12:00")).dt.total_seconds() / 3600 / BLOCK).values).astype(int)


def is_hit(d, w, K, o):
    """Trails whose light sits almost all in one pixel: cosmic rays. Says nothing when asteroids move too slowly to leave a trail."""
    if not len(o):
        return np.zeros(0, bool)
    r, x, y = np.arange(-10, 11), np.round(o[:, 0]).astype(int), np.round(o[:, 1]).astype(int)
    at = (y[:, None, None] + r[None, :, None], x[:, None, None] + r[None, None, :])
    j = o[:, 4].astype(int)
    c = d[at] * w[at] * np.array(K)[j]
    usual = np.array([(k * k).max() / (k * k).sum() for k in K])
    return c.max((1, 2)) > (usual[j] + .37) * c.sum((1, 2))


def _pictures(d, w, o):
    """A small picture around every trail, in units of the noise (times 6, to save space)."""
    p, r = np.round(o[:, :2]).astype(int), np.arange(-CUT, CUT + 1)
    at = (np.clip(p[:, 1, None, None] + r[None, :, None], 0, N - 1), np.clip(p[:, 0, None, None] + r[None, None, :], 0, N - 1))
    return np.clip(np.round(d[at] * np.sqrt(w[at]) * 6), -127, 127).astype("i1")


def sets(frames, spot, todo, done, hours=36.):
    """Which images to compare: (new images, helpers). Helpers only complete a set."""
    out, h, todo = [], frames.hours.values.astype(float), list(np.flatnonzero(todo & ~done))
    while todo:
        k = todo[0]
        d = np.hypot(*(spot - spot[k]).T)
        near = [i for i in np.argsort(d, kind="stable") if i != k and d[i] < NEAR and abs(h[i] - h[k]) < hours]
        first = [i for i in near if i in todo][:SET - 1]
        rest = [i for i in near if i not in todo][:SET - 1 - len(first)]
        todo = [i for i in todo if i != k and i not in first]
        out.append(([k] + first, rest))
    return out


class Sky:
    """Between an image's pixels and a flat map of the sky, both for one section."""

    def __init__(self, s):
        z = np.load(s.path("stars.npz"))
        self.ra, self.dec = z["sky0"]
        g = np.random.default_rng(0).permutation(len(z["X"]))[:20000]
        flat = np.c_[(z["ra"][g] - self.ra) * np.cos(np.radians(self.dec)), z["dec"][g] - self.dec] * 3600 / UNIT
        self.c = np.linalg.lstsq(poly(*z["X"][g].T, 4), flat, rcond=None)[0]
        a = poly(np.array([1944., 2144, 2044, 2044]), np.array([2044., 2044, 1944, 2144]), 4) @ self.c
        self.J = np.linalg.inv(np.stack([a[1] - a[0], a[3] - a[2]]) / 200)         # sky units (row) to pixels
        self.lo, self.hi = [f(poly(*np.array([[12., 12], [12, N - 12], [N - 12, 12], [N - 12, N - 12]]).T, 4) @ self.c, 0) for f in (np.min, np.max)]

    def flat(self, p, m):
        """pixels of an image whose map is m -> sky"""
        X = p.copy()
        for _ in range(4):
            X = X - (poly(*X.T) @ m - p)
        return poly(*X.T, 4) @ self.c

    def pixels(self, u, m):
        X = 2044 + (u - poly(np.array([2044.]), np.array([2044.]), 4) @ self.c) @ self.J
        for _ in range(4):
            X = X - (poly(*X.T, 4) @ self.c - u) @ self.J
        return poly(*X.T) @ m

    def radec(self, u):
        return self.ra + u[..., 0] * UNIT / 3600 / np.cos(np.radians(self.dec)), self.dec + u[..., 1] * UNIT / 3600


def frames_with_maps(s):
    fr = s.frames()
    M = {}
    for b in fr.batch.unique():
        z = np.load(s.path("light", b))
        M.update(zip(z["exposure"].astype(str), z["map"]))
    fr = fr[(fr.problem.fillna("") == "")].sort_values("hours", kind="stable").reset_index(drop=True)
    return fr, np.stack([M[x] for x in fr.exposure]) if len(fr) else np.zeros((0, 10, 2))


def trail_shapes(sky, v, seconds=66.4):
    """Three trail lengths that cover what the catalog objects do that day."""
    v = v[np.linalg.norm(v, axis=1) < np.quantile(np.linalg.norm(v, axis=1), .98)]
    r = np.linalg.norm(v, axis=1)
    way = np.median(v[r >= np.median(r)] / r[r >= np.median(r), None], 0)
    way /= np.linalg.norm(way)
    return [trail(*(way * q / UNIT @ sky.J * seconds / 3600)) for q in np.maximum(np.quantile(r, [.03, .5, .97]), 3)]


def searched(s, folder="moving"):
    """Exposures whose trails are already saved."""
    if not os.path.isdir(s.path(folder)):
        return set()
    return {x for f in os.listdir(s.path(folder)) if f.startswith("t") and f.endswith(".npz") and ".part" not in f for x in np.load(s.path(folder, f))["exposure"]}


def find(s, near, only=None, say=print, add=None, until=None, folder="moving"):
    """Step 1 for every image not searched yet, or those of one block. Each finished set is saved, so it can be stopped at any time."""
    os.makedirs(s.path(folder), exist_ok=True)
    fr, M = frames_with_maps(s)
    old = fr.exposure.isin(searched(s, folder)).values
    todo = ~old if only is None else ~old & (block(fr.time) == only)
    if not todo.any():
        return 0
    sky = Sky(s)
    spot = np.array([(poly([2044.], [2044.]) @ m)[0] for m in M])
    n, alone = 0, 0
    for new, rest in sets(fr, spot, todo, old):
        if until and time.time() > until:
            say("  out of time; the rest waits")
            break
        k = new + rest
        out, pics = [], []
        if len(k) > 1:
            with ThreadPoolExecutor(3) as ex:
                L = list(ex.map(lambda i: archive.read_image(s.keys(fr.exposure[i])[0]), k))
            D = np.stack([a[0] for a in L])
            Q = [a[1] | a[2] for a in L]
            del L
            if add is not None:
                for i, d in zip(k, D):
                    add(d, fr.hours[i], M[i])
            T = middle(D) if len(D) > 2 else None
            shapes = trail_shapes(sky, near)
            raw, cut = [], []
            for j in range(len(new)):
                d, w = difference(D, Q, j, T)
                o = find_trails(d, w, shapes)
                o = o[~is_hit(d, w, shapes, o)]
                raw.append(o)
                cut.append(_pictures(d, w, o))
                del d, w
            del D, T
            tree = [cKDTree(o[:, :2]) for o in raw]
            for j, (i, o) in enumerate(zip(new, raw)):
                ok = np.ones(len(o), bool)
                for q in range(len(raw)):
                    if q != j and len(o) and len(raw[q]):
                        ok &= np.isinf(tree[q].query(o[:, :2], distance_upper_bound=STILL)[0])
                # spikes and halos of very bright stars leave crowds of false trails
                if len(o):
                    ok &= np.array([len(x) for x in tree[j].query_ball_point(o[:, :2], 40)]) <= CROWD
                ok &= np.cumsum(ok) <= MOST
                u = sky.flat(o[:, :2], M[i]) if len(o) else np.zeros((0, 2))
                out.append(np.c_[np.full(ok.sum(), j), u[ok], o[ok]])
                pics.append(cut[j][ok])
        else:
            alone += 1
        name = f"{int(fr.hours[k[0]] * 1000):09d}_{fr.exposure[k[0]]}"
        O = np.concatenate(out) if out else np.zeros((0, 8))
        f = s.path(folder, f"p{name}.npz")
        np.savez_compressed(f + ".part.npz", pictures=np.concatenate(pics) if pics else np.zeros((0, 2 * CUT + 1, 2 * CUT + 1), "i1"))
        keep_file(f + ".part.npz", f)
        f = s.path(folder, f"t{name}.npz")
        np.savez(f + ".part.npz", exposure=fr.exposure.values[new].astype("U"), time=fr.time.values[new].astype("U"), image=O[:, 0].astype("u1"), sky=O[:, 1:3].astype("f4"),
                 pixel=O[:, 3:5].astype("f4"), strength=O[:, 5].astype("f2"), light=O[:, 6].astype("f4"), shape=O[:, 7].astype("u1"))
        keep_file(f + ".part.npz", f)
        n += len(new)
    if alone:
        say(f"  {alone} images had no partner at the same camera position and could not be searched")
    return n


# ---------- 2. paths ----------

def trails(s, since=None, folder="moving"):
    """All saved trails as one table, oldest first; `since` is a time."""
    L, zero = [], None
    for f in sorted(x for x in os.listdir(s.path(folder)) if x.startswith("t") and x.endswith(".npz") and ".part" not in x):
        z = np.load(s.path(folder, f))
        t = pd.to_datetime(z["time"], format="ISO8601")
        if not len(z["image"]) or (since is not None and t.max() < since):
            continue
        L.append(pd.DataFrame(dict(exposure=z["exposure"][z["image"]], time=t[z["image"]], x=z["sky"][:, 0].astype(float), y=z["sky"][:, 1].astype(float), px=z["pixel"][:, 0], py=z["pixel"][:, 1],
                                   sn=z["strength"].astype(float), light=z["light"].astype(float), file=f, row=np.arange(len(z["image"])))))
    if not L:
        return pd.DataFrame()
    O = pd.concat(L, ignore_index=True)
    O = O[O.time >= since] if since is not None else O
    O["hours"] = (O.time - pd.Timestamp("2026-01-01")).dt.total_seconds() / 3600
    return O.sort_values(["hours", "file", "row"], kind="stable").reset_index(drop=True)


def windows(h):
    """Cut the times into short runs: at every pause, and otherwise every WINDOW images."""
    gap = np.diff(h)
    cut = max(3 * np.median(gap), .06) if len(gap) else 1
    out, k = np.zeros(len(h), int), 0
    n = 0
    for i in range(1, len(h)):
        n += 1
        if gap[i - 1] > cut or n >= WINDOW:
            k, n = k + 1, 0
        out[i] = k
    return out


def _runs(g, allowed, sign, run):
    """Straight runs of trails inside one window."""
    T = np.sort(g.hours.unique())
    D = [g[g.hours == t] for t in T]
    X, n = [d[["x", "y"]].values for d in D], len(T)
    tree, seen, out = [cKDTree(x) for x in X], set(), []
    need = {2: 2, 3: 3, 4: 3}.get(n, 4 if np.ptp(T) > .3 else 3)
    for i in range(n):
        for j in range(i + 1, min(n, i + 2 + (n > 2))):
            dt = T[j] - T[i]
            L = tree[i].query_ball_tree(tree[j], allowed.fast / UNIT * dt)
            a = np.repeat(np.arange(len(L)), [len(x) for x in L])
            if not len(a):
                continue
            b = np.concatenate([np.array(x, int) for x in L])
            v = (X[j][b] - X[i][a]) / dt
            f1, f2, s1, s2 = D[i].light.values[a], D[j].light.values[b], D[i].sn.values[a], D[j].sn.values[b]
            k = allowed(v, sign) & (abs(np.log(f1 / f2)) < 1 + 3 / np.minimum(s1, s2))
            a, b, v = a[k], b[k], v[k]
            if not len(a):
                continue
            hit = np.full((len(a), n), -1)
            hit[:, i], hit[:, j] = a, b
            for m in range(n):
                if m not in (i, j):
                    d, q = tree[m].query(X[i][a] + v * (T[m] - T[i]), distance_upper_bound=1.3 + .5 * max(0, abs(m - i) - (j - i)))
                    ok = np.isfinite(d)
                    hit[ok, m] = q[ok]
            for row in np.unique(hit[(hit >= 0).sum(1) >= need], axis=0):
                key = tuple(row)
                if key in seen:
                    continue
                seen.add(key)
                ks = np.flatnonzero(row >= 0)
                t, P = T[ks], np.array([X[m][row[m]] for m in ks])
                c = np.polyfit(t - t.mean(), P, 1)
                if np.sqrt(((P - c[1] - np.outer(t - t.mean(), c[0]))**2).mean()) > .9 or not allowed(c[0], sign)[0]:
                    continue
                sn = np.array([D[m].sn.values[row[m]] for m in ks])
                out.append((run, t.mean(), *c[1], *c[0], len(ks), np.sqrt((np.clip(sn, 0, 15)**2).sum()), np.median([D[m].light.values[row[m]] for m in ks]), np.ptp(t)))
    return out


def link(O, sky, allowed, sign=1):
    """Join trails into paths. Returns one row per path with the trails that belong to it."""
    if not len(O):
        return pd.DataFrame()
    # whatever sits at the same place in the sky in other images is a star, not a moving object
    n = np.array([len(set(O.hours.values[j])) for j in cKDTree(O[["x", "y"]].values).query_ball_point(O[["x", "y"]].values, .8)])
    O = O[n <= max(2, .04 * O.hours.nunique())]
    home, O = O.index.values, O.reset_index(drop=True)
    times = np.sort(O.hours.unique())
    of = dict(zip(times, windows(times)))
    O = O.assign(run=O.hours.map(of))
    L = [r for k, g in O.groupby("run") for r in _runs(g, allowed, sign, k)]
    if not L:
        return pd.DataFrame()
    L = pd.DataFrame(L, columns="run t x y vx vy n q light span".split()).sort_values(["n", "q"], ascending=False, kind="stable").reset_index(drop=True)
    tree = {t: cKDTree(g[["x", "y"]].values) for t, g in O.groupby("hours")}
    where = {t: g.index.values for t, g in O.groupby("hours")}
    XY, SN, LT = O[["x", "y"]].values, O.sn.values, O.light.values
    T, X, W, F = L.t.values, L[["x", "y"]].values, L[["vx", "vy"]].values, L.light.values
    ev, pairs = .6 / np.maximum(L.span.values, .01), []          # ev: how well a run fixes its own speed
    by = {k: g.index.values for k, g in L.groupby("run")}
    for a in sorted(by):
        for b in range(a + 1, a + 4):
            if b not in by:
                continue
            A, B = by[a], by[b]
            far = np.median(T[B]) - np.median(T[A])
            if far > REACH / 2:
                continue
            tb, reach = cKDTree(X[B]), np.minimum(4 * ev[A] * far + 6, 150) + 20
            for i, js in zip(A, tb.query_ball_point(X[A] + W[A] * far, reach)):
                if not js:
                    continue
                j = B[js]
                v = (X[j] - X[i]) / (T[j] - T[i])[:, None]
                ok = (np.hypot(*(v - W[i]).T) < 4 * ev[i] + 4) & (np.hypot(*(v - W[j]).T) < 4 * ev[j] + 4) & (abs(np.log(F[i] / F[j])) < 1.2)
                ok[ok] = allowed(v[ok], sign) if ok.any() else ok[ok]
                pairs += [(i, u) for u in v[ok]]

    def grow(t0, x0, v):
        c = np.array([[0, 0], v, x0])
        for reach, tol in ((1., 2.), (1.8, 2.), (3., 2.), (REACH, 2.), (REACH, 1.6), (REACH, 1.6)):
            have = {}
            for t in times[(times >= t0 - reach) & (times <= t0 + reach)]:
                d, q = tree[t].query((c[0] * (t - t0) + c[1]) * (t - t0) + c[2], distance_upper_bound=tol)
                if d < tol:
                    have[t] = where[t][q]
            if len(have) < 3:
                return None
            tt, I = np.array(list(have)), np.array(list(have.values()))
            runs = {of[t] for t in tt}
            deg = 2 if np.ptp(tt) > 1.2 and len(runs) >= 3 else 1
            c = np.vstack([np.zeros((2 - deg, 2)), np.polyfit(tt - t0, XY[I], deg, w=np.minimum(SN[I], 15))])
        dt = tt - t0
        r = XY[I] - (c[0] * dt[:, None]**2 + c[1] * dt[:, None] + c[2])
        span = times[(times >= tt.min() - 1e-9) & (times <= tt.max() + 1e-9)]
        return dict(n=len(I), chances=len(span), runs=len(runs), rms=float(np.sqrt((r**2).sum(1).mean())), q=float(np.sqrt((np.clip(SN[I], 0, 15)**2).sum())), t0=t0,
                    x=c[2][0], y=c[2][1], vx=c[1][0], vy=c[1][1], ax=c[0][0], ay=c[0][1], light=float(np.median(LT[I])), span=float(np.ptp(tt)), rows=tuple(int(i) for i in I))
    done, out, taken = set(), [], np.zeros(len(L), bool)
    for i, v in pairs:
        if taken[i]:            # already part of a long path
            continue
        o = grow(T[i], X[i], v)
        if o and o["rows"] not in done and max(abs(o["ax"]), abs(o["ay"])) < 8 and allowed([o["vx"], o["vy"]], sign)[0]:
            done.add(o["rows"])
            out.append(o)
            if o["runs"] >= 5 and o["rms"] < SCATTER:
                dt = T - o["t0"]
                k = abs(dt) < REACH
                p = np.outer(dt**2, [o["ax"], o["ay"]]) + np.outer(dt, [o["vx"], o["vy"]]) + [o["x"], o["y"]]
                taken |= k & (np.hypot(*(p - X).T) < 1.5) & (np.hypot(*(W - [o["vx"], o["vy"]] - 2 * dt[:, None] * [o["ax"], o["ay"]]).T) < 4 * ev + 4)
    if not out:
        return pd.DataFrame()
    R = pd.DataFrame(out).sort_values(["runs", "n", "q"], ascending=False, kind="stable").reset_index(drop=True)
    used, keep = set(), []
    for r in R.itertuples():
        if len(used & set(r.rows)) <= .34 * r.n:
            keep.append(r.Index)
            used |= set(r.rows)
    R = R.loc[keep].reset_index(drop=True)
    R["rows"] = [tuple(int(home[i]) for i in x) for x in R.rows]
    return R


def accepted(R):
    """The rule a path must pass: seen in at least four runs, at least 8 images and a third of its chances if images come one by one."""
    if not len(R):
        return R
    return R[(R.runs >= 4) & (R.rms < SCATTER) & ((R.span < REACH) & (R.n >= 6) | (R.n >= 10)) & (R.n >= .35 * R.chances)]


# ---------- 3. names, and everything for one section ----------

def name_paths(R, sky, orbits, scope):
    """Catalog object for each path: the closest one that also moves the same way. `scope` says where the telescope was at each exposure."""
    out = []
    for r in R.itertuples():
        e = scope.iloc[int(np.argmin(abs(scope.hours.values - r.t0)))]
        dt = e.hours - r.t0
        u = np.array([(r.ax * dt + r.vx) * dt + r.x, (r.ay * dt + r.vy) * dt + r.y]) * UNIT
        at, speed = e[["x", "y", "z"]].values.astype(float), e[["vx", "vy", "vz"]].values.astype(float)
        a, b, _ = orbits.sky(e.t, at)
        v, mag = motions(orbits, e.t, at, speed, sky.dec)
        off = np.c_[((a - sky.ra + 180) % 360 - 180) * np.cos(np.radians(sky.dec)), b - sky.dec] * 3600 - u
        d, m = np.hypot(*off.T), np.hypot(*(v - np.array([r.vx, r.vy]) * UNIT).T)
        ok = np.flatnonzero((d < 60) & (m < 1.2 + .04 * np.linalg.norm(v, axis=1)))
        k = ok[np.argmin(d[ok])] if len(ok) else -1
        who = str(orbits.k["name"][k]) if k >= 0 else ""
        out.append(dict(name=who if k >= 0 and d[k] < SAME else "", possible="" if k >= 0 and d[k] < SAME else who, catalog_mag=round(float(mag[k]), 1) if k >= 0 else np.nan, off_arcsec=round(float(d[k]), 1) if k >= 0 else np.nan,
                        motion_off=round(float(m[k]), 2) if k >= 0 else np.nan))
    return pd.DataFrame(out, index=R.index)


def _stack(s, g, folder):
    """The small pictures of one path's trails added together."""
    t = [np.load(s.path(folder, "p" + f[1:]))["pictures"][q.row.values].astype("f4") / 6 for f, q in g.groupby("file") if os.path.exists(s.path(folder, "p" + f[1:]))]
    t = np.concatenate(t) if t else np.zeros((1, 2 * CUT + 1, 2 * CUT + 1), "f4")
    return np.clip(np.round(t.sum(0) / np.sqrt(len(t)) * 3), -127, 127).astype("i1")


def _load(s, folder):
    f = s.path(folder, "paths.pkl")
    return pd.read_pickle(f) if os.path.exists(f) else dict(paths=pd.DataFrame(), seen=pd.DataFrame(), pictures={}, next=1, until=None)


def join(s, near, orbits, scope, say=print, folder="moving"):
    """Step 2 and 3 for the newest images. Paths already known are replaced only by longer ones."""
    old = _load(s, folder)
    until = old["until"]
    O = trails(s, None if until is None else pd.Timestamp(until) - pd.Timedelta(hours=2 * REACH + 2), folder)
    if not len(O):
        return old
    sky, allowed = Sky(s), Allowed(near)
    mid = pd.Timedelta(seconds=float(scope.seconds.median()) / 2)
    for sign in (1, -1):
        R = accepted(link(O, sky, allowed, sign))
        if not len(R):
            continue
        names = name_paths(R, sky, orbits, scope) if sign > 0 else None
        for r in R.itertuples():
            g = O.loc[list(r.rows)]
            keys = set(zip(g.file, g.row))
            if len(old["seen"]):
                q = old["seen"]
                q = q[q.sign == sign]
                same = q[[k in keys for k in zip(q.file, q.row)]].path.value_counts()
                same = same[same > .34 * min(len(g), 12)]
                if len(same):
                    if old["paths"].set_index("path").images[same.index].max() >= len(g):
                        continue
                    old["paths"], old["seen"] = [x[~x.path.isin(same.index)] for x in (old["paths"], old["seen"])]
            n, old["next"] = old["next"], old["next"] + 1
            ra, dec = sky.radec(np.array([[r.x, r.y]]))
            row = dict(path=n, sign=sign, time=(pd.Timestamp("2026-01-01") + pd.Timedelta(hours=r.t0) + mid).isoformat(timespec="seconds"), ra=float(ra[0]), dec=float(dec[0]), east=r.vx * UNIT, north=r.vy * UNIT, east2=r.ax * UNIT, north2=r.ay * UNIT,
                       mag=ZERO - 2.5 * np.log10(r.light), images=r.n, chances=r.chances, runs=r.runs, hours=r.span, scatter=r.rms * UNIT, strength=r.q, **(names.loc[r.Index].to_dict() if names is not None else {}))
            old["paths"] = pd.concat([old["paths"], pd.DataFrame([row])], ignore_index=True)
            a, b = sky.radec(g[["x", "y"]].values)
            old["seen"] = pd.concat([old["seen"], pd.DataFrame(dict(path=n, sign=sign, exposure=g.exposure.values, time=(g.time + mid).dt.strftime("%Y-%m-%dT%H:%M:%S.%f").values, ra=a, dec=b, mag=ZERO - 2.5 * np.log10(g.light.values),
                                                                    strength=g.sn.values, x=g.px.values, y=g.py.values, file=g.file.values, row=g.row.values))], ignore_index=True)
            if sign > 0:
                old["pictures"][n] = _stack(s, g, folder)
    old["until"] = str(O.time.max())
    if len(old["paths"]):
        old["pictures"] = {k: v for k, v in old["pictures"].items() if k in set(old["paths"].path)}
    pd.to_pickle(old, s.path(folder, "paths.pkl.part"))
    keep_file(s.path(folder, "paths.pkl.part"), s.path(folder, "paths.pkl"))
    p = old["paths"]
    say(f"  {int((p.sign > 0).sum()) if len(p) else 0} paths so far, {int(((p.sign > 0) & (p.name == '')).sum()) if len(p) else 0} without a catalog match, {int((p.sign < 0).sum()) if len(p) else 0} backwards")
    for f in os.listdir(s.path(folder)):            # pictures of single trails are only needed while a path is being joined
        if f.startswith("p0") and int(f[1:10]) / 1000 < (O.time.max() - pd.to_datetime(s.frames().time, format="ISO8601").min()).total_seconds() / 3600 - KEEP_PICTURES * 24:
            os.remove(s.path(folder, f))
    return old


def where_was(frames, key, path=None):
    """The telescope's place at every exposure; `path` keeps earlier answers."""
    old = pd.read_csv(path) if path and os.path.exists(path) else pd.DataFrame(columns=["exposure"])
    todo = frames[~frames.exposure.isin(old.exposure)]

    def one(x):
        try:
            t, p, v = telescope(key(x))
            return dict(exposure=x, t=t, x=p[0], y=p[1], z=p[2], vx=v[0], vy=v[1], vz=v[2])
        except archive.Missing:
            return None
    with ThreadPoolExecutor(16) as ex:
        new = pd.DataFrame([r for r in ex.map(one, todo.exposure) if r])
    if len(new):
        new = new.merge(frames[["exposure", "time"] + (["seconds"] if "seconds" in frames else [])], on="exposure")
        if "seconds" not in new:
            new["seconds"] = 66.4
        new["time"] = pd.to_datetime(new.time).dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
        new["hours"] = (pd.to_datetime(new.time) - pd.Timestamp("2026-01-01")).dt.total_seconds() / 3600
        old = pd.concat([old, new], ignore_index=True) if len(old) else new
        if path:
            old.to_csv(path + ".part", index=False)
            keep_file(path + ".part", path)
    return old


def prepare(folder, frames, key, ra, dec, field, say=print):
    """What every section of one field needs today: orbits near it, the telescope's places, and how things move there."""
    os.makedirs(folder, exist_ok=True)
    scope = where_was(frames, key, os.path.join(folder, f"telescope_f{field}.csv"))
    scope = scope[scope.exposure.isin(frames.exposure)].sort_values("hours")
    if not len(scope):
        raise RuntimeError("no image headers could be read")
    orbits = Orbits(dict(np.load(fetch_catalog(folder, say=say))))
    blocks = block(scope.time)
    for b in np.unique(blocks):
        f, q = os.path.join(folder, f"near_f{field}_{b}.npz"), scope[blocks == b]
        if os.path.exists(f) and b < blocks.max() - 1:
            continue
        keep = np.zeros(len(orbits.k["a"]), bool)
        for e in q.iloc[np.unique(np.linspace(0, len(q) - 1, 3).astype(int))].itertuples():
            x, y, _ = orbits.sky(e.t, np.array([e.x, e.y, e.z]))
            keep |= (abs((x - ra + 180) % 360 - 180) * np.cos(np.radians(dec)) < 2.5) & (abs(y - dec) < 2.5)
        near, e = orbits.cut(keep), q.iloc[len(q) // 2]
        v, mag = motions(near, e.t, e[["x", "y", "z"]].values.astype(float), e[["vx", "vy", "vz"]].values.astype(float), dec)
        np.savez(f + ".part.npz", v=v[mag < 24.5], **{"orbit_" + n: x for n, x in near.k.items()})
        keep_file(f + ".part.npz", f)
        say(f"  field {field}: {int((mag < 24.5).sum())} catalog objects brighter than 24.5 within 2.5 degrees, {q.time.iloc[0][:10]}")


def section(folder, today, say=print, until=None, add=None, name="moving"):
    """Everything for one section folder; `prepare` must have run for its field."""
    s = Section(folder)
    scope = pd.read_csv(os.path.join(today, f"telescope_f{s.info['field']}.csv")).sort_values("hours")
    fr, _ = frames_with_maps(s)
    new, total = fr[~fr.exposure.isin(searched(s, name))], 0
    for b in np.unique(block(new.time)):
        f = os.path.join(today, f"near_f{s.info['field']}_{b}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        n = find(s, z["v"], b, say, add, until, name)
        if n:
            join(s, z["v"], Orbits({k[6:]: z[k] for k in z.files if k.startswith("orbit_")}), scope, say, name)
        total += n
        if until and time.time() > until:
            break
    say(f"  {total} images searched for moving objects")
    return total


# ---------- all sections together ----------

def same_object(P):
    """Join paths of one object from different sections and days: each must point at the other. Returns a group number per row."""
    t = (pd.to_datetime(P.time) - pd.Timestamp("2026-01-01")).dt.total_seconds().values / 3600
    c = np.cos(np.radians(P.dec.median()))
    X, V = np.c_[P.ra * c, P.dec] * 3600, P[["east", "north"]].values
    group = np.arange(len(P))
    for i in range(len(P)):
        for j in np.flatnonzero((t > t[i]) & (t < t[i] + 60)):
            dt = t[j] - t[i]
            if P.path.values[i] == P.path.values[j] and P.section.values[i] == P.section.values[j]:
                continue
            miss = np.hypot(*(X[j] - X[i] - (V[i] + V[j]) / 2 * dt))
            if miss < 2 + .15 * dt and np.hypot(*(V[j] - V[i])) < .4 + .12 * dt and abs(P.mag.values[i] - P.mag.values[j]) < 1.2:
                group[group == group[j]] = group[i]
    return group


def summary(out, folders, say=print, name="moving"):
    """moving_objects.csv, moving_observations.csv and a page with pictures of what is not in the catalog."""
    P, S, pics, back = [], [], {}, 0
    for f in folders:
        g = os.path.join(f, name, "paths.pkl")
        if not os.path.exists(g):
            continue
        d, sec = pd.read_pickle(g), os.path.basename(f)
        if len(d["paths"]):
            p = d["paths"]
            back += int((p.sign < 0).sum())
            P.append(p[p.sign > 0].assign(section=sec))
            S.append(d["seen"][d["seen"].sign > 0].assign(section=sec))
            pics.update({(sec, k): v for k, v in d["pictures"].items()})
    if not P or not sum(len(p) for p in P):
        return dict(paths=0, objects=0, unmatched=0, backwards=back)
    P, S = pd.concat(P, ignore_index=True), pd.concat(S, ignore_index=True)
    g = same_object(P)
    for k in np.unique(g):              # a name found for one part holds for the whole
        m = g == k
        names = P.name[m][P.name[m] != ""]
        P.loc[m, "name"] = names.mode()[0] if len(names) else ""
    named = P.name != ""
    P["object"] = np.where(named, P.name, "u" + pd.Series(g).astype(str))
    first = P[~named].sort_values("time").object.unique()       # number the unmatched by when they were first seen
    P["object"] = P.object.replace({o: f"unmatched {i + 1}" for i, o in enumerate(first)})
    S = S.merge(P[["section", "path", "object"]], on=["section", "path"])
    P = P.sort_values(["object", "time"], kind="stable")
    cols = "object name possible section path time ra dec east north mag images chances hours scatter strength catalog_mag off_arcsec motion_off".split()
    P[cols].rename(columns=dict(name="catalog_name", possible="possible_match", east="arcsec_per_hour_east", north="arcsec_per_hour_north", scatter="scatter_arcsec")).round(
        dict(ra=6, dec=6, arcsec_per_hour_east=2, arcsec_per_hour_north=2, mag=2, hours=1, scatter_arcsec=3, strength=1)).to_csv(os.path.join(out, "moving_objects.csv"), index=False)
    S.sort_values(["object", "time"])[["object", "section", "exposure", "time", "ra", "dec", "mag", "strength", "x", "y"]].round(dict(ra=7, dec=7, mag=2, strength=1, x=2, y=2)).to_csv(os.path.join(out, "moving_observations.csv"), index=False)
    n = P.object.nunique()
    u = int(P[P.name == ""].object.nunique())
    _page(os.path.join(out, "moving.html"), P[P.name == ""], pics, n, u, back)
    say(f"moving objects: {n - u} in the catalog, {u} not in it, {back} false ones from the backwards search")
    return dict(paths=len(P), objects=n, unmatched=u, backwards=back)


def _page(path, P, pics, n, u, back, most=400):
    import base64
    import html
    rows = []
    for o, g in list(P.groupby("object", sort=False))[:most]:
        r = g.sort_values("strength").iloc[-1]
        z = pics.get((r.section, r.path))
        img = ""
        if z is not None:
            z = cv2.resize((np.clip(z.astype("f4") / 3 / 14 + .25, 0, 1) * 255).astype("u1"), None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
            img = f'<img alt="{html.escape(o)}" width="115" src="data:image/png;base64,{base64.b64encode(cv2.imencode(".png", z)[1]).decode()}">'
        rows.append(f"<tr><td>{img}<td>{html.escape(o)}{"<br>perhaps " + html.escape(r.possible) if r.possible else ""}<td>{r.time[:16].replace('T', ' ')}<td>{r.ra:.5f} {r.dec:.5f}<td>{r.mag:.1f}<td>{np.hypot(r.east, r.north):.0f}<td>{int(g.images.sum())}<td>{(pd.to_datetime(g.time).max() - pd.to_datetime(g.time).min()).total_seconds() / 3600 + g.hours.mean():.1f}")
    open(path, "w").write(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Moving objects</title>
<style>body{{font:16px system-ui;margin:1rem;max-width:70rem}}div{{overflow-x:auto}}td,th{{padding:.3rem .6rem;text-align:left;border-bottom:1px solid #ccc}}</style>
<h1>Moving objects not in the catalog</h1><p>{n} moving objects were followed. {n - u} match an orbit in the Minor Planet Center's catalog and {u} do not. Those {u} are candidates, not discoveries.
The same search for objects moving backwards gave {back} paths, which is about how many false ones to expect. Positions are as seen from Roman.</p>
<div><table><tr><th>Picture<th>Label<th>Time (UTC)<th>Position<th>Magnitude<th>Arcsec per hour<th>Images<th>Hours followed</tr>{''.join(rows)}</table></div>""")

