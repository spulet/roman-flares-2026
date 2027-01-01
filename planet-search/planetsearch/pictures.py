"""Go back to the images for every dip: is it really there, and does the missing light come from that star?

The star is compared with others of the same brightness on the same strip of the detector, so the errors
are the ones actually seen there. When a neighbor dims instead, the center of the light shifts."""
import threading
import warnings
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import archive
from .archive import SIZE as N
from .kept import Kept
from .measure import poly

warnings.filterwarnings("ignore", "All-NaN|Mean of empty|Degrees of freedom|invalid value|divide by zero")
CIRCLES = (1.0, 1.8, 3.0, 4.5)
PIXEL_MAS = 110             # one pixel on the sky, in thousandths of an arcsecond
HALF = 20                   # rows kept above and below the star
# The brightest pixel of most stars brighter than magnitude 18.3 fills up before an image ends. The archive then uses the earlier part of the
# exposure, so the light is still good: 20 known variable stars, most of them eclipsing, were once thrown out for this.
OVER = "passed, star partly overexposed"
_g = np.arange(-6, 7)
_AREA = np.array([np.clip(q + .5 - np.hypot(*np.meshgrid(_g, _g)), 0, 1).sum() for q in CIRCLES])


def _row_percentile(a, p):
    a = np.sort(a, 1)
    n = np.isfinite(a).sum(1)
    r = np.arange(len(a))
    k = p / 100 * (n - 1)
    lo = np.floor(k).astype(int)
    return a[r, lo] + (k - lo) * (a[r, np.minimum(lo + 1, n - 1)] - a[r, lo])


def _measure(d, x, y):
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    S = d[iy[:, None, None] + _g[None, :, None], ix[:, None, None] + _g[None, None, :]].astype("f8")
    gx, gy = ix[:, None, None] + _g[None, None, :] - x[:, None, None], iy[:, None, None] + _g[None, :, None] - y[:, None, None]
    rr = np.hypot(gx, gy)
    F = np.stack([(S * np.clip(r + .5 - rr, 0, 1)).sum((1, 2)) for r in CIRCLES], 1)
    b = _row_percentile(np.where((rr > 3) & (rr < 6), S, np.nan).reshape(len(S), -1), 25)
    T = (S - b[:, None, None]) * np.exp(-rr**2 / 2)
    s = T.sum((1, 2))
    return F - b[:, None] * _AREA, (T * gx).sum((1, 2)) / s * 2, (T * gy).sum((1, 2)) / s * 2


def _line(B, y, use, cut):
    w = use.copy()
    for _ in range(3):
        c = np.linalg.lstsq(B[w], y[w], rcond=None)[0]
        e = np.abs(y - B @ c) if y.ndim == 1 else np.hypot(*(y - B @ c).T)
        w = use & (e < cut * np.median(e[w]))
    return B @ c


def spread(v):
    return 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))


def check_star(D, i0, frames, strips, pairs, others, depth, sign=1):
    """frames: rows of D's image table that were read; strips: what read_strip gave, with the first row number.
    pairs: [(images in the dip, images to compare with)], as positions in `frames`. others: all images outside the dip."""
    X, mg = D["X"], D["mag"]
    maps = D["maps"][frames]
    close = np.hypot(*(X - X[i0]).T) < 12
    strip = np.abs(X[:, 1] - X[i0, 1]) < HALF + 6
    fainter = 1.                        # bright stars are rare, so they are compared with fainter ones too. Those are noisier, which only makes the test stricter
    while fainter < 3 and (strip & (mg > mg[i0] - 1) & (mg < mg[i0] + fainter)).sum() < 90:
        fainter += .25
    cand = np.where(strip & (((mg > mg[i0] - 1) & (mg < mg[i0] + fainter)) | close))[0]
    B3 = poly(*X[cand].T)
    P = np.stack([B3 @ m for m in maps])
    P[:, :, 1] -= np.array([s[0] for s in strips])[:, None]
    ok = ((P[:, :, 1] > 7.5) & (P[:, :, 1] < 2 * HALF - 7.5) & (P[:, :, 0] > 8) & (P[:, :, 0] < N - 9)).all(0)
    if not ok[cand == i0].all():
        return dict(note="too close to the detector's edge")
    sel, P = cand[ok], P[:, ok]
    j, n, K = int(np.where(sel == i0)[0][0]), len(sel), len(frames)
    if n < 40:
        return dict(note="too few comparison stars")
    F, cx, cy, sat, bad = np.full((K, n, 4), np.nan), np.full((K, n), np.nan), np.full((K, n), np.nan), 0, np.zeros(K, bool)
    u = X[sel, 0] / 2044 - 1
    for k, (_, d, s, b) in enumerate(strips):
        d = np.where(np.isfinite(d), d, np.nanmedian(d))
        x, y, dx, dy = P[k, :, 0], P[k, :, 1], 0, 0
        B = np.stack([np.ones(n), u, u**2, (y - y.mean()) / 20], 1)
        for _ in range(3):
            f, ax, ay = _measure(d, x + dx, y + dy)
            g = (np.abs(ax) < 1.5) & (np.abs(ay) < 1.5)
            c = _line(B, np.c_[ax, ay], g, 2.5)
            dx, dy = dx + c[:, 0], dy + c[:, 1]
        F[k], cx[k], cy[k] = f, ax, ay
        qx, qy = int(round(x[j])), int(round(y[j]))
        sat += int(s[qy, qx])
        bad[k] = b[qy - 1:qy + 2, qx - 1:qx + 2].any()
    med = np.nanmedian(F, 0)
    R = F / med[None]
    ref = (med[:, 2] > 0) & (np.nanstd(R[:, :, 2], 0) < .08)
    ref[j] = False
    if ref.sum() < 30:
        return dict(note="too few steady comparison stars")
    B = np.stack([np.ones(n), u, u**2], 1)
    for k in range(K):
        for a in range(4):
            R[k, :, a] /= _line(B, R[k, :, a], ref & np.isfinite(R[k, :, a]), 3 * 1.4826)
        for q in (cx, cy):
            w = ref & (np.abs(q[k]) < 1)
            q[k] -= B @ np.linalg.lstsq(B[w], q[k][w], rcond=None)[0]
    diff = lambda A: np.mean([np.nanmean(A[o], 0) - np.nanmean(A[i], 0) for i, o in pairs], 0)
    dep, sx, sy = diff(R), -diff(cx), -diff(cy)
    inn = np.unique(np.concatenate([i for i, _ in pairs]))
    every = np.nanmedian([np.nanmean(R[o], 0) for o in others], 0) - np.nanmean(R[inn], 0)
    sim = np.where(ref & (np.abs(mg[sel] - mg[i0]) < .5))[0]
    if len(sim) < 25:                   # the nearest in brightness, however far
        k = np.where(ref)[0]
        sim = k[np.argsort(np.abs(mg[sel][k] - mg[i0]))[:25]]
    if len(sim) < 15:
        return dict(note="too few stars of the same brightness")
    shape = np.nanmedian(med[sim] / med[sim][:, 1:2], 0)
    grow = lambda a: dep[j, a] * med[j, a] / (dep[j, 1] * med[j, 1]) / shape[a]
    egrow = lambda a: spread(dep[sim, a] * med[sim, a] / med[sim, 1] / shape[a]) / abs(dep[j, 1])
    ex, ey = spread(sx[sim]), spread(sy[sim])
    dd = np.hypot(*(X[sel] - X[i0]).T)
    near = ref & (dd < 400) & (dd > 12)
    o = dict(note="", depth_pct=sign * dep[j, 1] * 100, error_pct=spread(dep[sim, 1]) * 100, depth_all_pct=sign * every[j, 1] * 100,
             growth=grow(2), growth_error=egrow(2), shift_strength=float(np.hypot(sx[j] / ex, sy[j] / ey)),
             offset_mas=float(np.hypot(sx[j], sy[j]) / abs(dep[j, 1]) * PIXEL_MAS), offset_error_mas=float(np.hypot(ex, ey) / 2**.5 / abs(dep[j, 1]) * PIXEL_MAS),
             nearby_pct=float(np.nanmedian(dep[near, 1]) * 100 * sign), overexposed=sat, bad_in_dip=int(bad[inn].sum()), images_in_dip=len(inn))
    o["image_strength"] = o["depth_pct"] / o["error_pct"]
    o["other_strength"] = o["depth_all_pct"] / (spread(every[sim, 1]) * 100)
    strong = o["image_strength"] >= 4
    nearly = o["image_strength"] >= 3.5 and o["other_strength"] >= 3.5
    seen = ((strong or nearly) and .6 < o["depth_pct"] / depth < 1.6 and .5 < o["depth_all_pct"] / depth < 1.6
            and abs(o["growth"] - 1) < max(.4, 2.5 * o["growth_error"]) and abs(o["nearby_pct"]) < .25 * depth)
    why = ("not confirmed in the images" if not seen else "light comes from beside the star" if o["shift_strength"] >= 4 else
           "flagged pixels during the dip" if bad[inn].sum() >= .5 * len(inn) else "")
    o.update(passed=why == "", why=why or ("passed, light slightly off center" if o["shift_strength"] >= 3 else OVER if sat else "passed" if strong else "passed, but only just"))   # 3 to 4 happens to about 1 in 50 steady stars
    return o


def check(section, D, cand, plan, say=print, threads=32, keep=True):
    """cand: table with star, d (magnitudes, + for a dip). plan(row) -> (pairs, others) as rows of D's image table."""
    names = list(D["frames"].exposure)
    keys = [section.keys(x)[0] for x in names]
    store = Kept(section) if keep else None
    rows = [(r, *plan(r)) for r in cand.itertuples()]
    need = [np.unique(np.concatenate([np.concatenate(p) for p in pairs] + list(others))) if pairs else np.zeros(0, int) for _, pairs, others in rows]

    def index(k):
        try:
            return store.where(keys[k]) if store else archive.strip_index(keys[k])
        except (archive.Missing, ValueError, IOError):
            return None

    index_lock, waiting = threading.Lock(), {}

    def find(k):
        """The layout of one image file, looked up once, and only if a strip must really be fetched."""
        with index_lock:
            f = waiting.get(k)
            mine = f is None
            if mine:
                f = waiting[k] = Future()
        if mine:
            try:
                f.set_result(index(k))
            except BaseException as x:          # the others that wait for it must not wait forever
                f.set_exception(x)
        return f.result()

    def strip(a):
        k, i0, had = a
        y = int(round(float((poly(*D["X"][[i0]].T) @ D["maps"][k])[0, 1])))
        if y - HALF < 0 or y + HALF + 1 > N:
            return None
        if (names[k], y - HALF) in had:
            return had[names[k], y - HALF]
        where = find(k)
        if where is None:
            return None
        try:
            return (y - HALF, *archive.read_strip(keys[k], y - HALF, y + HALF + 1, where))
        except (archive.Missing, ValueError, IOError):
            return None
    out, fresh, again = [], 0, 0
    with ThreadPoolExecutor(threads) as ex:
        ahead = []                          # strips for the next few stars are fetched while one is analyzed
        for n, (r, pairs, others) in enumerate(rows):
            while len(ahead) < min(n + 6, len(rows)):
                m = len(ahead)
                had = store.strips(D["X"][rows[m][0].star]) if store else {}
                ahead.append((had, [ex.submit(strip, (k, rows[m][0].star, had)) for k in need[m]]))
            had, S = ahead[n][0], [f.result() for f in ahead[n][1]]
            ahead[n] = None
            use = need[n]
            if store:
                store.keep(D["X"][r.star], had, {(names[k], s[0]): s for k, s in zip(use, S) if s})
                fresh += sum(s is not None and (names[k], s[0]) not in had for k, s in zip(use, S))
                again += sum(s is not None and (names[k], s[0]) in had for k, s in zip(use, S))
            good = np.array([s is not None for s in S], bool)
            pos = {k: i for i, k in enumerate(use[good])}
            f = lambda q: np.array([pos[k] for k in q if k in pos], int)
            pp, oo = [(f(a), f(b)) for a, b in pairs], [f(q) for q in others]
            pp, oo = [(a, b) for a, b in pp if len(a) and len(b)], [q for q in oo if len(q)]
            depth = (1 - 10**(-.4 * abs(r.d))) * 100
            if not len(good) or good.mean() < .9 or not pp or not oo:
                o = dict(note="images missing or star too close to the edge")
            else:
                o = check_star(D, r.star, use[good], [s for s in S if s], pp, oo, depth, 1 if r.d > 0 else -1)
            o.setdefault("passed", False)
            o.setdefault("why", "could not be tested: " + o["note"])
            out.append(dict(star=r.star, **o))
    if store:
        store.finish()
        say(f"  picture strips: {fresh:,} downloaded, {again:,} kept from before")
    return pd.DataFrame(out)


def visit_plan(lay):
    """Compare each visit in the dip with the visit that put the star on the same pixels."""
    def plan(r):
        vs = range(int(r.a), int(r.a + r.L))
        f = lambda v: np.where(lay.visit == v)[0]
        pairs = [(f(v), f(lay.partner[v])) for v in vs if lay.partner[v] >= 0 and lay.partner[v] not in vs]
        others = [f(v) for v in range(lay.n) if v not in vs]
        return pairs or [(np.concatenate([f(v) for v in vs]), np.concatenate(others))], others
    return plan
