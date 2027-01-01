"""Dip search for long unbroken watches, such as the February survey (an image every 12 minutes for weeks).

It looks for single dips, and for dips that come back at a steady interval. Only a repeating dip gives a cycle
length, so repeats are ranked first. Histories are handled a block of stars at a time to keep memory use low."""
import json
import os

import numba
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binom

from .archive import SIZE as N
from .clean import MAG_BANDS, ZERO, _waves, nmed, pick_frames, scatter, zero_points
from .files import whole
from .measure import poly

DT = .25                                   # hours per time step
DURATIONS = (1., 1.5, 2., 3., 4., 6., 8.)   # single dips, hours
FOLD = (1.5, 3., 6.)                       # repeating dips, hours
SINGLE, REPEAT = 7.5, 8.5                  # usual pass marks (strengths needed); `--single` and `--repeat` change them for one run
BLOCK = 8000
PACE = 10                                  # images in 2 hours that the changing-star limit is made for (one every 12 minutes)
SHORT = 72.                                # a watch of fewer hours than this is short: many dips then line up by luck
SMOOTH, SEPARATE = -20., 20.               # shape scores: below the first a smooth wave, above the second separate dips


# ---------- cleaning, without holding everything in memory ----------

def _table(section):
    """All measured light as one file on disk per circle size, ordered by star then time."""
    fr = section.frames()
    o = np.argsort(fr.hours.astype(float).values, kind="stable")
    col = np.empty(len(o), int)
    col[o] = np.arange(len(o))
    ns = len(np.load(section.path("stars.npz"))["X"])
    paths = [section.path("tmp", f"table{i}.npy") for i in (0, 1)]
    mark = section.path("tmp", "table.json")
    if not (os.path.exists(mark) and json.load(open(mark)) == [ns, len(fr)]):
        T = [np.lib.format.open_memmap(p, "w+", "f4", (ns, len(fr))) for p in paths]
        for b, g in fr.groupby("batch", sort=False):
            z = np.load(section.path("light", b))["light"]
            for i in (0, 1):
                T[i][:, col[g.index.values]] = z[i]
        for t in T:
            t.flush()
        with whole(mark) as part, open(part, "w") as f:
            json.dump([ns, len(fr)], f)
    maps = np.concatenate([np.load(section.path("light", b))["map"] for b in fr.batch.unique()])[o]
    sat = sum(np.unpackbits(np.load(section.path("light", b))["sat"], 1, count=len(g)).sum(1) for b, g in fr.groupby("batch", sort=False)) / len(fr)
    return fr.iloc[o].reset_index(drop=True), [np.load(p, mmap_mode="r") for p in paths], maps, sat


def mags(F):
    with np.errstate(all="ignore"):
        return -2.5 * np.log10(np.where(F > 0, F, np.nan)).astype("f4")


class Histories:
    """Cleaned histories of one long section, produced block by block."""

    def __init__(self, section, say=print):
        z = np.load(section.path("stars.npz"))
        fr, T, maps, sat = _table(section)
        X = z["X"]
        rng = np.random.default_rng(0)
        k = np.unique(np.linspace(0, len(fr) - 1, min(60, len(fr))).astype(int))
        some = mags(np.array(T[0][:, k]))
        raw, wob = nmed(some), scatter(some - np.nanmedian(some, 0))
        cov = np.isfinite(some).mean(1)
        d, i = cKDTree(np.c_[z["ref_x"], z["ref_y"]]).query(X, distance_upper_bound=.7)
        g = np.isfinite(d)
        cat = np.full(len(X), np.nan)
        cat[g] = ZERO + mags(z["ref_aper"][i[g]])
        g &= (cat > 16.5) & (cat < 18.5)
        mag = raw + np.nanmedian(cat[g] - raw[g])
        listed = np.isfinite(cKDTree(np.c_[z["ref_x"], z["ref_y"]]).query(X, distance_upper_bound=.8)[0])
        core = ~listed & (((sat > .3) & (mag > 17.2)) | (mag < 16))
        near = np.isfinite(cKDTree(X[core]).query(X, distance_upper_bound=10)[0]) if core.any() else np.zeros(len(X), bool)
        keep = ~core & (X.min(1) > 30) & (X.max(1) < N - 30) & (cov > .5) & np.isfinite(mag)
        # calibration stars: bright, steady, always seen
        c = np.where(keep & ~near & (mag > 16.8) & (mag < 19.5) & (cov > .9) & (sat < .05))[0]
        c = c[wob[c] < np.nanquantile(wob[c], .7)]
        c = np.sort(rng.permutation(c)[:6000])
        P = mags(np.array(T[1][c]))
        bad = pick_frames(fr, zero_points(P, X[c], 1)[0], mag[c])
        if bad.all():
            raise RuntimeError(f"no image could be used: this part of the sky has only {len(c)} bright, steady stars to compare images with, and about 230 are needed")
        if bad.any():
            say(f"  left out {bad.sum()} of {len(bad)} images")
        self.use, self.T, self.maps = np.where(~bad)[0], T, maps[~bad]
        self.frames = fr[~bad].reset_index(drop=True)
        self.hours = self.frames.hours.values.astype(float) - float(self.frames.hours.values[0])
        self.fix, self.phase, resid = [], [], None
        for a in (0, 1):
            L0 = mags(np.array(T[a][c][:, self.use]))
            L, med, s = zero_points(L0, X[c])
            B = poly(*X[c].T)
            D = np.nan_to_num(L0 - L)                               # what was taken out: exactly a smooth surface per image
            self.fix.append(np.linalg.lstsq(B, D, rcond=None)[0])
            ph = {}
            ks = np.arange(0, len(self.use), max(1, len(self.use) // 150))
            for lo, hi in zip(MAG_BANDS[:-1], MAG_BANDS[1:]):
                q = np.where(keep & ~near & (mag >= lo) & (mag < hi) & (cov > .8))[0]
                if len(q) < 300:
                    continue
                q = np.sort(q[wob[q] < np.nanquantile(wob[q], .7)][:])
                q = np.sort(rng.permutation(q)[:2500])
                M = mags(np.array(T[a][q])[:, self.use[ks]]) - (poly(*X[q].T) @ self.fix[a][:, ks]).astype("f4")
                R = M - nmed(M)[:, None]
                F = _waves(np.einsum("ij,kjl->ikl", poly(*X[q].T), self.maps[ks]))
                ok = np.isfinite(R)
                F = F - (F * ok[..., None]).sum(1, keepdims=True) / np.maximum(ok.sum(1), 1)[:, None, None]
                x, y = F[ok], R[ok].astype("f8")
                w = np.abs(y) < .05
                for _ in range(3):
                    b = np.linalg.lstsq(x[w], y[w], rcond=None)[0]
                    e = y - x @ b
                    w = np.abs(e) < 3.5 * 1.4826 * np.median(np.abs(e))
                ph[lo, hi] = b
            self.phase.append(ph)
        from . import leftout
        self.left = leftout.dropped(X, z["ra"], z["dec"], mag, core, cov > .5)
        self.star = np.where(keep)[0]
        self.X, self.mag, self.sat, self.listed = X[keep], mag[keep], sat[keep], listed[keep]
        self.ra, self.dec, self.beside = z["ra"][keep], z["dec"][keep], near[keep]
        # patterns shared by steady stars, taken from the calibration stars
        q = np.searchsorted(self.star, c)
        R = self._clean(q, 1)
        s = scatter(R)
        Z = np.nan_to_num(np.clip(R / s[:, None], -4, 4))[s < np.nanquantile(s, .6)]
        n = min(5, max(1, len(self.use) // 60))
        self.shared = np.linalg.svd(Z, full_matrices=False)[2][:n]
        self.places = positions(self.maps, self.hours)
        # typical slow wobble at each brightness. A star's own value is only trusted later, with its dips masked out
        e = np.array([0, 17.5, 18.5, 19.5, 20.5, 99])
        band = np.digitize(self.mag, e) - 1
        self.red = {d: np.ones(len(self.mag)) for d in set(DURATIONS + FOLD)}
        for b in range(5):
            q = np.where((band == b) & (self.mag > 16.3))[0]
            if len(q) < 50:
                continue
            q = np.sort(rng.permutation(q)[:1500])
            M = self.block(q)
            noise = _noise(M, self.hours)
            S, C = _steps(M, self.hours, noise)
            for d in self.red:
                if d <= self.hours[-1] / 4:
                    self.red[d][band == b] = np.nanmedian(_single(S, C, noise, d))

    def _clean(self, i, a):
        """Histories of kept stars i in circle a: camera effects out, middle at zero, larger = fainter."""
        s = self.star[i]
        B = poly(*self.X[i].T)
        order = np.argsort(s)
        M = np.empty((len(s), len(self.use)), "f4")
        M[order] = mags(np.array(self.T[a][s[order]])[:, self.use])
        M -= (B @ self.fix[a]).astype("f4")
        for (lo, hi), c in self.phase[a].items():
            q = np.where((self.mag[i] >= lo) & (self.mag[i] < hi))[0]
            for k in range(0, M.shape[1], 200):
                if len(q):
                    M[q, k:k + 200] -= (_waves(np.einsum("ij,kjl->ikl", B[q], self.maps[k:k + 200])) @ c).astype("f4")
        return M - nmed(M)[:, None]

    def block(self, i, a=1, add=None):
        M = self._clean(i, a)
        if add is not None:
            M = M + add
        s = scatter(M)[:, None]
        W = np.nan_to_num(np.clip(M / s, -3, 3))
        M = M - (((W @ self.shared.T) @ self.shared) * s).astype("f4")
        return same_pixels(flatten(M, self.hours), self.hours, self.places)


def positions(maps, hours, reach=.35):
    """Groups of images in which every star fell on the same pixels, seen on at least three separate occasions.

    The telescope steps between a few positions. If one of them puts a star on a weak pixel, the star seems to dim
    each time the telescope returns there."""
    p = np.stack([(poly([2044.], [2044.]) @ m)[0] for m in maps])
    left, out = np.isfinite(p).all(1), []
    while left.any():
        i = np.where(left)[0]
        n = [(np.hypot(*(p[i] - p[k]).T) < reach).sum() for k in i[:400]]
        c = p[i[int(np.argmax(n))]]
        c = np.median(p[i][np.hypot(*(p[i] - c).T) < reach], 0)
        g = i[np.hypot(*(p[i] - c).T) < reach]
        if len(g) < 5:
            break
        left[g] = False
        visit = np.cumsum(np.r_[0, np.diff(hours[g]) > 1.5])
        if visit[-1] >= 2:
            out.append([g[visit == v] for v in range(visit[-1] + 1)])
    return out


K = 1.


def same_pixels(M, hours, places):
    """Take out what each star always does at each telescope position. One dip cannot fake that: each occasion counts once."""
    if len(places) < 2:
        return M
    M = M.copy()
    noise = _noise(M, hours)
    for occasions in places:
        v = np.stack([np.nanmean(M[:, g], 1) for g in occasions], 1)
        e = np.sqrt(1 / np.sum([len(g) for g in occasions])) * 1.25 * noise + 1e-6
        e = np.hypot(e, K * np.nanstd(v, 1) / len(occasions)**.5)    # occasions that disagree are the star, not the camera
        o = np.nan_to_num(nmed(v))
        M[:, np.concatenate(occasions)] -= (o * np.maximum(0, 1 - (e / np.maximum(np.abs(o), 1e-6))**2)).astype("f4")[:, None]
    return M


def flatten(M, hours, window=24.):
    """Take out slow changes of the star itself: a running middle value over one day."""
    if np.ptp(hours) < 1.5 * window:
        return M - nmed(M)[:, None]
    knots = np.arange(hours[0], hours[-1] + window / 4, window / 4)
    v = np.stack([nmed(M[:, np.abs(hours - k) <= window / 2]) if (np.abs(hours - k) <= window / 2).sum() > 10 else np.full(len(M), np.nan) for k in knots], 1)
    ok = np.isfinite(v).any(0)
    v, knots = v[:, ok], knots[ok]
    if len(knots) < 2:
        return M - nmed(M)[:, None]
    for i in np.where(~np.isfinite(v).all(1))[0]:        # a star without images for a day: join the days beside it, for this star only
        g = np.isfinite(v[i])
        v[i] = np.interp(knots, knots[g], v[i][g]) if g.any() else 0
    j = np.clip(np.searchsorted(knots, hours) - 1, 0, len(knots) - 2)
    f = np.clip((hours - knots[j]) / (knots[j + 1] - knots[j]), 0, 1).astype("f4")
    return M - (v[:, j] * (1 - f) + v[:, j + 1] * f)


# ---------- searching ----------

def _steps(M, hours, noise):
    """Sum the history onto an even time grid. Single wild points are pulled in first."""
    nb = int(hours[-1] / DT) + 1
    k = np.minimum((hours / DT).astype(int), nb - 1)
    x = np.clip(M, -8 * noise[:, None], 8 * noise[:, None])
    ok = np.isfinite(x)
    S, C = np.zeros((nb, len(M)), "f8"), np.zeros((nb, len(M)), "f8")
    np.add.at(S, k, np.where(ok, x, 0).T)
    np.add.at(C, k, ok.T.astype("f8"))
    return S.T, C.T


@numba.njit(parallel=True, error_model="numpy", cache=True)
def _dips(S, C, noise, red, w, side, typical):
    """Depth, its error and the tilt for a dip of w steps at every time step, one star per processor thread at a time."""
    n, nb = S.shape
    m = nb - w + 1
    D, E, L = np.empty((n, m)), np.empty((n, m)), np.empty((n, m))
    few, few_beside = max(3, .5 * typical * w), max(2, .4 * typical * side)
    for i in numba.prange(n):
        cs, cc = np.zeros(nb + 1), np.zeros(nb + 1)
        for k in range(nb):
            cs[k + 1], cc[k + 1] = cs[k] + S[i, k], cc[k] + C[i, k]
        f = max(noise[i], .002)
        for a in range(m):
            p, q, u, v = max(a - 1 - side, 0), max(a - 1, 0), min(a + w + 1, nb), min(a + w + 1 + side, nb)
            n1, l, r = cc[a + w] - cc[a], cc[q] - cc[p], cc[v] - cc[u]
            if n1 >= few and l >= few_beside and r >= few_beside:
                ml, mr = (cs[q] - cs[p]) / l, (cs[v] - cs[u]) / r
                D[i, a] = (cs[a + w] - cs[a]) / n1 - (ml * l + mr * r) / (l + r)
                E[i, a] = f * np.sqrt(1 / n1 + 1 / (l + r)) * red[i]
                L[i, a] = abs(ml - mr)
            else:
                D[i, a] = E[i, a] = L[i, a] = np.nan
    return D, E, L


def _single(S, C, noise, dur, red=None):
    """Depth and strength of a dip of this length centered on every time step, against the brightness on both sides."""
    w = max(int(round(dur / DT)), 1)
    f8 = lambda x: np.ascontiguousarray(x, dtype="f8")
    d, e, tilt = _dips(f8(S), f8(C), f8(noise), np.ones(len(S)) if red is None else f8(red), w, max(w, int(1.5 / DT)), float(np.nanmedian(C.sum(1)) / S.shape[1]))
    if red is None:
        return np.maximum(1.4826 * nmed(np.abs(d / e)), 1.)     # how much slow wobbles add to the plain image noise
    return d, e, tilt


@numba.njit(parallel=True, fastmath=True, cache=True)
def _fold(num, den, periods, minimum):
    """Best repeating dip per star. num, den: strength-weighted sums, time by star (0 where not observed).
    Stars are handled 64 at a time so that the processor can add them side by side."""
    nt, n = num.shape
    out = np.zeros((n, 4))
    G = 64
    for g in numba.prange((n + G - 1) // G):
        i0, m = g * G, min(G, n - g * G)
        A, B = np.zeros((nt, G), np.float32), np.zeros((nt, G), np.float32)
        A[:, :m] = num[:, i0:i0 + m]
        B[:, :m] = den[:, i0:i0 + m]
        a, b, top, c, best = np.zeros(G, np.float32), np.zeros(G, np.float32), np.zeros(G, np.float32), np.zeros(G, np.float32), np.zeros(G, np.float32)
        for q in range(len(periods)):
            p = periods[q]
            for t0 in range(min(int(np.ceil(p)), nt)):
                a[:] = 0
                b[:] = 0
                top[:] = 0
                c[:] = 0
                x = t0 + .5
                while x < nt:
                    k = int(x)
                    for s in range(G):
                        a[s] += A[k, s]
                        b[s] += B[k, s]
                        c[s] += np.float32(1) if B[k, s] > 0 else np.float32(0)
                        top[s] = max(top[s], A[k, s])
                    x += p
                hit = False
                for s in range(G):
                    hit |= (a[s] > 0) & (a[s] * a[s] > best[s] * b[s])
                if hit:
                    for s in range(m):
                        if a[s] > 0 and a[s] * a[s] > best[s] * b[s] and c[s] >= minimum:
                            if top[s] < (.72 if c[s] < 4 else .5) * a[s]:       # one deep event alone is not a repeat
                                best[s] = a[s] * a[s] / b[s]
                                out[i0 + s, 0], out[i0 + s, 1], out[i0 + s, 2], out[i0 + s, 3] = np.sqrt(best[s]), p, t0, c[s]
    return out


def periods_for(total, dur, shortest):
    """Trial cycles close enough together that dips drift by less than half their length from the middle of the watch. `_look` sharpens them."""
    p, out = shortest, []
    while p < total * .9:
        out.append(p)
        p += dur * p / total
    return np.array(out)


def search(M, hours, noise, shortest, red):
    """Single and repeating dips in cleaned histories (larger = fainter). Returns two tables indexed by row of M."""
    S, C = _steps(M, hours, noise)
    one = np.zeros((len(M), 6))
    for dur in DURATIONS:
        if dur > hours[-1] / 4:
            continue
        d, e, tilt = _single(S, C, noise, dur, red[dur])
        s = np.nan_to_num(np.where(tilt < .35 * np.abs(d), d / e, 0))
        k = s.argmax(1)
        r = np.arange(len(M))
        u = s[r, k] > one[:, 0]
        one[u] = np.c_[s[r, k], (k + max(int(round(dur / DT)), 1) / 2) * DT, np.full(len(M), dur), d[r, k], d[r, k] / e[r, k], C.sum(1)][u]
    rep = np.zeros((len(M), 6))
    for dur in FOLD:
        if dur > hours[-1] / 8:
            continue
        d, e, _ = _single(S, C, noise, dur, red[dur])
        step = max(int(round(dur / 3 / DT)), 1)
        ok = np.isfinite(d)
        num, den = np.where(ok, d / e**2, 0)[:, ::step].T.astype("f4"), np.where(ok, 1 / e**2, 0)[:, ::step].T.astype("f4")
        p = periods_for(hours[-1], dur, max(shortest, 3 * dur)) / (DT * step)
        if not len(p):
            continue
        b = _fold(num, den, p, 2)
        u = b[:, 0] > rep[:, 0]
        mid = (b[:, 2] * step + max(int(round(dur / DT)), 1) / 2) * DT
        rep[u] = np.c_[b[:, 0], b[:, 1] * DT * step, mid, np.full(len(M), dur), b[:, 3], np.zeros(len(M))][u]
    return (pd.DataFrame(one[:, :4], columns=["strength", "middle", "length", "d"]),
            pd.DataFrame(rep[:, :5], columns=["strength", "cycle", "middle", "length", "times_seen"]))


def _inside(hours, middle, length, cycle=None):
    x = hours - middle
    if cycle:
        x = (x + cycle / 2) % cycle - cycle / 2
    return np.abs(x) <= length / 2


def _wobble(y, hours, noise, length):
    """How much larger than plain image noise this star's own ups and downs are, over the length of the dip."""
    v = []
    for f in (0, .5):
        k = np.floor(hours / length + f).astype(int)
        ok = np.isfinite(y)
        n = np.bincount(k[ok], minlength=k.max() + 1)
        m = np.bincount(k[ok], y[ok], minlength=k.max() + 1) / np.maximum(n, 1)
        g = (n[1:] >= 2) & (n[:-1] >= 2)
        v.append(((m[1:] - m[:-1]) / np.sqrt(1 / np.maximum(n[1:], 1) + 1 / np.maximum(n[:-1], 1)))[g])
    v = np.concatenate(v)
    return max(1., 1.4826 * float(np.median(np.abs(v))) / noise) if len(v) > 6 else 1.5


def _look(y, hours, noise, middle, length, cycle):
    """Closer look at one candidate."""
    y, ok = y.astype("f8"), np.isfinite(y)
    if cycle:           # sharpen the cycle, middle and length
        best = (0, cycle, middle, length)
        n = max(hours[-1] / cycle, 1)
        for L in np.array([.6, .8, 1., 1.3]) * length:
            for p in cycle + np.linspace(-1, 1, 21) * length / n / 2:
                x = (hours - middle + p / 2) % p - p / 2
                for c in np.linspace(-.5, .5, 9) * length:
                    i, o = ok & (np.abs(x - c) <= L / 2), ok & (np.abs(x - c) > .6 * L) & (np.abs(x - c) < 2.5 * L)
                    if i.sum() > 2 and o.sum() > 2:
                        s = (y[i].mean() - y[o].mean()) / np.sqrt(1 / i.sum() + 1 / o.sum())
                        if s > best[0]:
                            best = (s, p, middle + c, L)
        _, cycle, middle, length = best
    inn = _inside(hours, middle, length, cycle) & ok
    ev = np.round((hours - middle) / cycle).astype(int) if cycle else np.zeros(len(hours), int)
    dep, num = [], []
    for e in np.unique(ev[inn]):
        i = inn & (ev == e)
        x = np.abs(hours - middle - (e * cycle if cycle else 0))
        o = ok & (x > .6 * length) & (x < max(2.5 * length, .5 * length + 2))
        if i.sum() >= 2 and o.sum() >= 4:
            dep.append((e, np.mean(y[i]) - np.mean(y[o]), noise * np.sqrt(1 / i.sum() + 1 / o.sum())))
            num.append(i.sum())
    o = dict(middle=middle, length=length, cycle=cycle or np.nan, events=len(dep), images=int(inn.sum()))
    if not dep:
        return o | dict(ok=False, d=0., steady=0.)
    e, d, er = np.array(dep).T
    w = 1 / er**2
    o["d"] = float((d * w).sum() / w.sum())
    away = ok & ~_inside(hours, middle, 1.6 * length, cycle)
    base = np.median(y[away]) if away.any() else 0
    o["typical"] = float(np.median(y[inn]) - base) / o["d"] if o["d"] > 0 else 0
    o["strength"] = float((d * w).sum() / np.sqrt(w.sum())) / _wobble(np.where(away, y - base, np.nan), hours, noise, length)
    x = np.sort(y[inn] - base)
    o["without_best"] = float(x[:-1].mean() / o["d"]) if len(x) > 2 and o["d"] > 0 else 0
    o["ok"] = o["typical"] > .6 and o["without_best"] > .6
    if cycle:
        o["agree"] = float(((d - o["d"])**2 * w).sum() / max(len(d) - 1, 1))
        odd = e.astype(int) % 2 == 1
        if odd.any() and (~odd).any():
            q = [((d[s] * w[s]).sum() / w[s].sum(), 1 / w[s].sum()) for s in (odd, ~odd)]
            o["odd_even"] = float(abs(q[0][0] - q[1][0]) / np.sqrt(q[0][1] + q[1][1]))
        half = _inside(hours, middle + cycle / 2, length, cycle) & ok
        if half.sum() > 2:
            o["second_dip"] = float((y[half].mean() - base) / (noise / np.sqrt(half.sum())))
        seen = np.sum(d > 3 * er)
        o["events_clear"] = int(seen)
        o["ok"] &= bool(seen >= 2 and np.mean(d > .4 * o["d"]) >= .7 and o["agree"] < 6)
    return o


@numba.njit(cache=True)
def _best_fits(t, v, cycles, centers, halves):
    """Squares left over after the best wave, and after the best repeating dip (V-shaped or flat-bottomed). v has a mean of zero."""
    n, vv = len(v), (v * v).sum()
    wave = dip = vv
    for p in cycles:
        A = np.zeros((2, 2))
        B, m = np.zeros(2), np.zeros(2)
        for i in range(n):
            g = np.array((np.sin(2 * np.pi * t[i] / p), np.cos(2 * np.pi * t[i] / p)))
            for j in range(2):
                m[j] += g[j]
                B[j] += g[j] * v[i]
                for k in range(2):
                    A[j, k] += g[j] * g[k]
        for j in range(2):
            for k in range(2):
                A[j, k] -= m[j] * m[k] / n
        det = A[0, 0] * A[1, 1] - A[0, 1]**2
        if det > 1e-9 * n * n:
            wave = min(wave, vv - (B[0]**2 * A[1, 1] - 2 * B[0] * B[1] * A[0, 1] + B[1]**2 * A[0, 0]) / det)
        for c in centers:
            for w in halves:
                s1, s2, q1, q2, x1, x2 = 0., 0., 0., 0., 0., 0.
                for i in range(n):
                    d = abs((t[i] - c + p / 2) % p - p / 2)
                    if d < w:
                        f = 1 - d / w
                        g2 = min(1.6 * f, 1.)
                        s1 += f
                        s2 += g2
                        q1 += f * f
                        q2 += g2 * g2
                        x1 += f * v[i]
                        x2 += g2 * v[i]
                for s_, q_, x_ in ((s1, q1, x1), (s2, q2, x2)):
                    q_ -= s_ * s_ / n
                    if x_ > 0 and q_ > 1e-9:
                        dip = min(dip, vv - x_ * x_ / q_)
    return wave, dip


def shape(y, hours, middle, length, cycle):
    """Separate dips or a smooth wave? How much better repeating dips fit than the best single wave, in units of the image noise squared.
    y: larger = fainter during the dip. Above SEPARATE: dips, flat in between. Below SMOOTH: a wave, as pulsing stars make."""
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return np.nan
    m = np.median(y[ok])
    ok &= np.abs(y - m) < 6 * max(1.4826 * np.median(np.abs(y[ok] - m)), .002)
    t, v = hours[ok].astype("f8"), y[ok].astype("f8")
    noise2 = (np.median(np.abs(np.diff(v))) / .954)**2
    reach = min(.06, 1.3 / max(np.ptp(t), 1))                 # the cycle may be off by this share
    wave, dip = _best_fits(t, v - v.mean(), cycle * np.linspace(1 - reach, 1 + reach, 41), middle + np.linspace(-.5, .5, 13) * length, np.array([.3, .45, .6, .8]) * length)
    return float((wave - dip) / max(noise2, 1e-12))


def _noise(M, hours):
    g = np.where(np.diff(hours) < 1)[0]
    return 1.4826 * nmed(np.abs(M[:, g + 1] - M[:, g])) / 2**.5


def changing(M, noise, hours):
    """Too unsteady for a dip search: the spread of 2-hour averages is far above what the image noise allows.
    More than PACE images in 2 hours do not make the limit stricter: that set aside stars with deep dips in the 21-hour watch."""
    k = (hours / 2).astype(int)
    b = np.stack([np.nanmean(M[:, k == j], 1) if (k == j).sum() > 3 else np.full(len(M), np.nan) for j in np.unique(k)], 1)
    return 1.4826 * nmed(np.abs(b)) > np.maximum(4 * noise / np.sqrt(np.clip(np.median(np.bincount(k)), 1, PACE)), .004) * 1.5


def pass_marks(single=None, repeat=None):
    """The strengths needed for single and repeating dips: the usual ones unless others are given."""
    return SINGLE if single is None else float(single), REPEAT if repeat is None else float(repeat)


def run(H, stars=None, flip=False, add=None, shortest=None, faintest=21., say=print, single=None, repeat=None):
    """Search stars of a Histories object. Returns (singles, repeats, stars searched)."""
    single, repeat = pass_marks(single, repeat)
    stars = np.where((H.mag > 16.3) & (H.mag < faintest))[0] if stars is None else stars
    shortest = shortest or max(min(9.6, H.hours[-1] / 4), 4.)
    A, B, done, unsteady, state = [], [], 0, [], []
    for a in range(0, len(stars), BLOCK):
        i = stars[a:a + BLOCK]
        M = H.block(i, add=None if add is None else add[a:a + BLOCK])
        if flip:
            M = -M
        noise = _noise(M, H.hours)
        un = changing(M, noise, H.hours)
        unsteady.append(i[un])
        cov = np.isfinite(M).mean(1)
        j = np.where(~un & (noise < .04) & (cov > .7))[0]
        done += len(j)
        state.append(pd.DataFrame(dict(star=i, noise=noise, gaps=cov <= .7, aside=un, searched=np.isin(np.arange(len(i)), j))))
        one, rep = search(M[j], H.hours, noise[j], shortest, {d: v[i[j]] for d, v in H.red.items()})
        for t, cut, out, cyc in ((one, single, A, False), (rep, repeat, B, True)):
            for q in np.where(t.strength > (.8 if cyc else 1) * cut)[0]:
                r = t.iloc[q]
                v = _look(M[j[q]], H.hours, noise[j[q]], r.middle, r.length, r.cycle if cyc else None)
                if v["ok"] and v["strength"] > cut:
                    out.append(dict(star=int(i[j[q]]), row=int(a + j[q]), noise=float(noise[j[q]]), **v))
    f = lambda x: pd.DataFrame(x).drop(columns="ok") if x else pd.DataFrame(columns=["star", "row", "strength", "middle", "length", "cycle", "d"])
    A, B = f(A), f(B)
    A = A[~A.star.isin(B.star)].reset_index(drop=True)
    return A, B, dict(searched=done, unsteady=np.concatenate(unsteady) if unsteady else np.zeros(0, int),
                      state=pd.concat(state, ignore_index=True) if state else None)


def hint(H, rows):
    """Strongest single dip and bump of stars that were not searched, for the list worth measuring again."""
    out = []
    for a in range(0, len(rows), 2000):
        M = H.block(rows[a:a + 2000])
        noise = _noise(M, H.hours)
        noise = np.where(np.isfinite(noise) & (noise > 0), noise, 9.)
        S, C = _steps(M, H.hours, noise)
        best = np.zeros((len(M), 4))
        for dur in DURATIONS:
            if dur > H.hours[-1] / 4:
                continue
            d, e, tilt = _single(S, C, noise, dur, np.ones(len(M)))
            for j, sign in ((0, 1), (2, -1)):
                s = np.nan_to_num(np.where(tilt < .35 * np.abs(d), sign * d / e, 0))
                s /= np.maximum(1.4826 * nmed(np.abs(s - nmed(s)[:, None])), 1)[:, None]    # its own ups and downs count as noise
                k = s.argmax(1)
                v = s[np.arange(len(M)), k]
                u = v > best[:, j]
                best[u, j], best[u, j + 1] = v[u], d[np.arange(len(M)), k][u]
        out.append(best)
    b = np.concatenate(out) if out else np.zeros((0, 4))
    return (b[:, 0], b[:, 1]), (b[:, 2], b[:, 3])


def mark_shared(t, tol=.5, hours=None):
    """Dips that many stars show at the same moment, or with the same cycle, come from the camera.

    In a short watch with many dips several line up by luck, so there the count is compared with the number luck predicts.
    `luck` is the chance of at least that many. It is 0 in a long watch, such as the February survey: the strict count alone decides. hours: times of the images, for the length of the watch without its gaps."""
    if not len(t):
        return t.assign(same_time=0, luck=1.)
    m = t.middle.values.astype(float)
    c = t.cycle.values if "cycle" in t else np.full(len(t), np.nan)
    watched = len(np.unique(np.floor(np.asarray(hours) / tol))) * tol if hours is not None else np.ptp(m)
    n, luck = [], []
    for i in range(len(t)):
        same = np.abs(m - m[i]) < tol
        share = min(2 * tol / max(watched, 2 * tol), 1.)
        if np.isfinite(c[i]):
            alike = np.abs(c / c[i] - 1) < .01
            same &= alike
            share *= max(alike.mean(), 1 / len(t))
        n.append(int(same.sum()) - 1)
        luck.append(0. if hours is None or np.ptp(hours) >= SHORT else float(binom.sf(n[-1] - 1, len(t) - 1, share)) if len(t) > 1 else 1.)
    return t.assign(same_time=n, luck=luck)


def from_camera(same_time, luck):
    """At least five other stars at the same moment, and in a short watch also far more than luck explains (less than 1 chance in 1,000)."""
    return (same_time >= 5) & (luck < 1e-3)


def recovery(H, n=8000, seed=1, faintest=20., shortest=None, single=None, repeat=None):
    """Add repeating dips to real stars and count how many come back with the right cycle."""
    rng = np.random.default_rng(seed)
    pool = np.where((H.mag > 16.3) & (H.mag < faintest))[0]
    I = np.sort(rng.choice(pool, min(n, len(pool)), False))
    T = H.hours[-1]
    lo = shortest or max(min(9.6, T / 4), 4.)
    depth, cyc = np.exp(rng.uniform(np.log(.003), np.log(.05), len(I))), np.exp(rng.uniform(np.log(lo * 1.05), np.log(max(T / 2.2, lo * 1.2)), len(I)))
    length = np.clip(3 * (cyc / 72)**(1 / 3) * rng.uniform(.6, 1.1, len(I)), 1, cyc / 4)
    x = (H.hours[None] - rng.uniform(0, cyc)[:, None] + cyc[:, None] / 2) % cyc[:, None] - cyc[:, None] / 2
    add = (-2.5 * np.log10(1 - depth[:, None] * np.clip((1 - np.abs(x) / (length[:, None] / 2)) / .2, 0, 1))).astype("f4")
    A, B, _ = run(H, I, add=add, shortest=shortest, single=single, repeat=repeat)
    got, right, kept = (np.zeros(len(I), bool) for _ in range(3))
    got[A.row.values.astype(int)] = True
    got[B.row.values.astype(int)] = True
    if len(B):
        r = B.row.values.astype(int)
        ratio = B.cycle.values / cyc[r]
        right[r] = np.min([np.abs(ratio / q - 1) for q in (1, .5, 2)], 0) < .03
        M = H.block(I[r], add=add[r])
        s = np.array([shape(M[k], H.hours, x.middle, x.length, x.cycle) for k, x in enumerate(B.itertuples())])
        kept[r] = right[r] & ~(s < SMOOTH)
    e = [.003, .005, .01, .02, .03, .05]
    return pd.DataFrame([dict(depth_from_pct=100 * a, depth_to_pct=100 * b, planted=int(g.sum()), found_pct=round(100 * got[g].mean(), 1),
                              right_cycle_pct=round(100 * right[g].mean(), 1), not_called_wave_pct=round(100 * kept[g].mean(), 1)) for a, b in zip(e[:-1], e[1:]) for g in [(depth >= a) & (depth < b)]])


def flickers(y, hours, r):
    """True when the "dip" jumps up and down between neighboring images, which a camera fault does and a passing planet cannot."""
    x = hours - r.middle
    if np.isfinite(getattr(r, "cycle", np.nan)):
        x = (x + r.cycle / 2) % r.cycle - r.cycle / 2
    step = np.abs(np.diff(y))
    both = (np.abs(x[1:]) <= r.length / 2) & (np.abs(x[:-1]) <= r.length / 2) & (np.diff(hours) < .5 * r.length)
    a, b = step[both & np.isfinite(step)], step[~both & np.isfinite(step)]
    return bool(len(a) >= 2 and len(b) >= 10 and np.median(a) > max(.6 * abs(r.d), 4 * np.median(b)))


def season_plan(H, per_event=6, events=3):
    """Pictures to compare: images in up to three events, each with the images just before and after it."""
    def plan(r):
        ok = np.arange(len(H.hours))
        cyc = r.cycle if np.isfinite(getattr(r, "cycle", np.nan)) else None
        n = int((H.hours[-1] - r.middle) // cyc) + 1 if cyc else 1
        first = -int(r.middle // cyc) if cyc else 0
        pairs = []
        for e in range(first, n):
            x = np.abs(H.hours - r.middle - (e * cyc if cyc else 0))
            i, o = ok[x <= .4 * r.length], ok[(x > .65 * r.length) & (x < max(2.5 * r.length, .5 * r.length + 2))]
            if len(i) >= 2 and len(o) >= 4:
                pairs.append((i[np.argsort(x[i])[:per_event]], o[np.argsort(x[o])[:per_event + 2]]))
        pairs = pairs[:events]
        return pairs, [o for _, o in pairs]
    return plan
