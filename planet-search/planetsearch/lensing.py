"""One-time, smooth, evenly shaped brightenings: what a planet drifting without a star would cause by its gravity (step 1 of the gravity search).

Separate from the planet search: nothing else in this program calls it. It reads one measured section and writes `lensing.csv`, `lensing_planted.csv`
and `lensing.json` there. An event must be seen from before its rise to after its fall, happen once, fit an even bump better than a flare or a
wave, and leave the star quiet the rest of the time. The same search is run upside down; those finds are mostly eclipsing stars,
so their number does not show how many upright finds are false. Finds are candidates: flares with slow rises, variable stars and moving objects can look the same.

usage: python -m planetsearch.lensing --folder SECTION [--no-test]"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import least_squares

from . import marks, season as S
from .clean import scatter

WIDTHS = (20., 40., 80., 160., 320., 640., 1280.)     # full width at half height, minutes; those too long for the watch are skipped
FAINTEST, NOISIEST = 23., .15
KEEP, PASS = 7., 9.                                   # strength needed to be looked at closely, and to pass
BLOCK = 5000


def amplification(u):
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


def point(x, w, u0=.7):
    """Excess light when a point passes a point, scaled to a height of 1. x and w (full width at half height) in the same unit."""
    top = amplification(u0) - 1
    u = np.linspace(u0, u0 + 6, 4000)
    half = np.interp(-.5 * top, -(amplification(u) - 1), u)
    te = w / 2 / np.sqrt(half**2 - u0**2)
    return (amplification(np.hypot(u0, x / te)) - 1) / top


def bump(x, w, p):
    """An even bump: p near 2 is pointed with wide wings, p of 8 or more has a flat top, as when the lens looks smaller than the star."""
    return 1 / (1 + np.abs(2 * x / w)**p)


def filters(t, w, flat):
    """Weights that measure the height of a bump centered at each time step, against a level and a slope around it."""
    rows = []
    for c in np.arange(t[0] + w, t[-1] - w + 1e-6, w / 8):
        x = t - c
        j = np.where(np.abs(x) <= 2 * w + 30)[0]
        inside = np.abs(x[j]) < w / 2
        if inside.sum() < 5 or (x[j] < -.65 * w).sum() < 5 or (x[j] > .65 * w).sum() < 5 or np.diff(t[j]).max() > max(15, w / 3):
            continue
        f = bump(x[j], w, 8.) if flat else point(x[j], w)
        X = np.c_[np.ones(len(j)), x[j] / w, f]
        C = np.linalg.inv(X.T @ X)
        rows.append((c, j, (C @ X.T)[2], C[2, 2], np.linalg.qr(X)[0]))
    if len(rows) < 3:
        return None
    n = len(rows)
    r = np.concatenate([np.full(len(a[1]), i) for i, a in enumerate(rows)])
    q = np.concatenate([a[1] for a in rows])
    m = lambda v: sparse.csr_matrix((np.concatenate(v).astype("f4"), (r, q)), (n, len(t)))
    return dict(w=w, flat=flat, c=np.array([a[0] for a in rows]), V=np.array([a[3] for a in rows]), W=m([a[2] for a in rows]), R=m([np.ones(len(a[1])) for a in rows]),
                Q=[m([a[4][:, k] for a in rows]) for k in range(3)], dof=np.array([len(a[1]) - 3 for a in rows]))


def measure(B, noise, F):
    """Height and strength for every star and center. Poor fits count against a find."""
    h = (F["W"] @ B.T).T
    rss = np.maximum((F["R"] @ (B * B).T).T - sum(((q @ B.T).T)**2 for q in F["Q"]), 0)
    chi = np.sqrt(rss / F["dof"]) / noise[:, None]
    return h, h / (noise[:, None] * np.sqrt(F["V"])) / np.maximum(chi, 1)


def spikes(M, noise):
    """Take out points far off in one or two images only: cosmic rays and bad pixels. The same rule for bright and faint points."""
    n = M.shape[1]
    J = np.clip(np.arange(n)[:, None] + np.arange(-5, 6), 0, n - 1)
    L = np.empty(M.shape, "f4")
    for a in range(0, n, 200):
        L[:, a:a + 200] = np.nanmedian(M[:, J[a:a + 200]], 2)
    gap = ~(np.abs(M - L) < 3.5 * noise[:, None])
    out = np.where(gap, L, M)
    return np.nan_to_num(out), gap


def _fit(f, starts, low, high, t, y, noise):
    """Best fit of level + height * shape. The level and height are solved exactly for each trial shape."""
    def solve(p):
        g = f(t, *p)
        X = np.c_[np.ones(len(t)), g]
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        return X @ c, c
    best = (np.inf, None, None)
    for p0 in starts:
        p0 = np.clip(p0, np.array(low) + 1e-6, np.array(high) - 1e-6)
        try:
            r = least_squares(lambda p: (y - solve(p)[0]) / noise, p0, bounds=(low, high), loss="soft_l1", f_scale=3., x_scale=np.maximum(np.abs(p0), 1e-2), max_nfev=60)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if 2 * r.cost < best[0]:
            best = (2 * r.cost, r.x, solve(r.x)[1])
    return best


def flare(t, start, rise, fade):
    x = t - start
    return np.where(x < 0, np.exp(-.5 * (np.minimum(x, 0) / rise)**2), np.exp(-np.maximum(x, 0) / fade))


def compare(t, y, noise, c, w):
    """Fit an even bump, a flare and a wave to one record (larger = brighter). Positive differences favor the bump."""
    if len(t) > 1500:                               # a long record: only the days around the event, or averaging would smear short events away
        near = np.abs(t - c) < max(8 * w, 1440)
        t, y = t[near], y[near]
    T = t[-1] - t[0]
    k = max(1, len(t) // 1500)                      # long records are averaged a little, for speed
    if k > 1:
        n = len(t) // k * k
        t, y, noise = t[:n].reshape(-1, k).mean(1), y[:n].reshape(-1, k).mean(1), noise / k**.5
    qb, pb, cb = _fit(lambda t, a, b, p: bump(t - a, b, p), [(c, w, 2.5), (c, w, 6), (c, .7 * w, 3), (c, 1.4 * w, 3)], (t[0], 8, 1.6), (t[-1], T, 14), t, y, noise)
    if pb is None:
        return None
    c0, w0, (c, w, p) = c, w, pb
    r = y - cb[0] - cb[1] * bump(t - c, w, p)
    q = np.floor((t - t[0]) / max(w / 2, 20, 5.5 * np.median(np.diff(t)))).astype(int)
    m = np.array([r[q == i].mean() for i in np.unique(q) if (q == i).sum() > 4])
    side = lambda s: ((s * (t - c) > .65 * w) & (s * (t - c) < 2 * w + 30))
    inn = np.abs(t - c) < .3 * w
    steps = [(y[inn].mean() - y[side(s)].mean()) / cb[1] if inn.any() and side(s).sum() > 4 and cb[1] else 0 for s in (-1, 1)]
    left = float(np.sqrt(np.mean(m**2)) / abs(cb[1])) if len(m) and cb[1] else 9.
    qf = qs = np.nan                                # not worth fitting: it fails already
    room = float(min(c - t[0], t[-1] - c) / w)
    if left < .25 and min(steps) > .4 and room > .9 and cb[1] > 0:
        c1, w1, c, w = c, w, c0, w0
        qf, *_ = _fit(flare, [(c - .3 * w, .1 * w, w), (c, .4 * w, .6 * w), (c + .2 * w, .5 * w, .3 * w)], (t[0], .5, 2), (t[-1], T, 2 * T), t, y, noise)
        qs = np.inf
        for cycle in np.geomspace(1.2 * w, 2 * T, 60):      # one wave with an overtone, any period
            a = 2 * np.pi * t / cycle
            X = np.c_[np.ones(len(t)), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)]
            g = np.ones(len(t))
            for _ in range(3):
                z = (y - X @ np.linalg.lstsq(X * g[:, None], y * g, rcond=None)[0]) / noise
                g = (1 + (z / 3)**2)**-.25
            qs = min(qs, 2 * 9 * (np.sqrt(1 + (z / 3)**2) - 1).sum())
        c, w = c1, w1
    return dict(center=c, width=w, pointed=p, height=cb[1], flare_worse=qf - qb, wave_worse=qs - qb, left_over=left,
                before=steps[0], after=steps[1], room=room)


def passed(e, cut=PASS):
    """The checks. Set on detectors 5, 10 and 15 of the 21-hour watch, with planted events. An event needs twice its own width of watching on
    both sides: with less, slow wobbles of ordinary stars look the same."""
    return ((e.strength > cut) & (e.height > 0) & (e.small_circle_ratio.between(.75, 1.35)) & (e.flare_worse > 0) & (e.wave_worse > 10) & (e.left_over < .2)
            & (e.before > .5) & (e.after > .5) & (e.room > 2) & (e.replaced < .3) & (~e.changing | (e.left_over < .1)))


def look(H, i, F, t, red=None, add=None, bad=None):
    """Search one block of stars. Returns the close look at every star whose best bump, up or down, is strong enough.
    bad: images to leave out for each star, before any cleaning, because it sat on a faulty or overexposed pixel. A star with too few left is skipped."""
    if bad is not None:
        add = np.where(bad.rows(i), np.float32(np.nan), np.float32(0) if add is None else add)
    M, M0 = H.block(i, add=add), H.block(i, a=0, add=add)
    noise = S._noise(M, H.hours)
    un = S.changing(M, noise, H.hours)
    ok = np.where((noise < NOISIEST) & (np.isfinite(M).mean(1) > .7))[0]
    noise, i = noise[ok], i[ok]
    B, gap = spikes(-M[ok], noise)
    B0 = np.where(gap, np.nan, -M0[ok])
    best = {s: [np.zeros(len(ok)), np.zeros(len(ok)), np.zeros(len(ok))] for s in (1, -1)}
    own = []
    band = np.clip(H.mag[i].astype(int), 16, 22) - 16
    for a, f in enumerate(F):
        h, s = measure(B, noise, f)
        q = 1.4826 * np.median(np.abs(s - np.median(s, 1)[:, None]), 1)
        own.append([np.median(q[band == b]) if (band == b).sum() > 30 else np.nan for b in range(7)])
        if red is not None:                         # slow wobbles: as usual for this brightness, and the star's own where they can be told from the event
            z = np.maximum(red[a][band], 1)
            if f["w"] < (t[-1] - t[0]) / 12:
                z = np.maximum(z, q)
            s = s / z[:, None]
        for sign in (1, -1):
            k = (sign * s).argmax(1)
            v = (sign * s)[np.arange(len(k)), k]
            u = v > best[sign][0]
            for x, y in zip(best[sign], (v, f["c"][k], np.full(len(k), f["w"]))):
                x[u] = y[u]
    if red is None:
        return np.array(own)
    out = []
    for sign in (1, -1):
        v, c, w = best[sign]
        for j in np.where(v > KEEP)[0]:
            r = compare(t, sign * B[j].astype("f8"), noise[j], c[j], w[j])
            if r is None:
                continue
            g = bump(t - r["center"], r["width"], r["pointed"])
            z = np.isfinite(B0[j])
            small = np.polyfit(g[z], sign * B0[j][z], 1)[0] / r["height"] if z.sum() > 20 and r["height"] else 0
            near = np.abs(t - r["center"]) < r["width"]
            out.append(dict(star=int(i[j]), way="up" if sign > 0 else "upside down", strength=v[j], **r, small_circle_ratio=small, replaced=float(gap[j][near].mean()) if near.any() else 1.,
                            noise=float(noise[j]), changing=bool(un[ok[j]])))
    return out


def run(section, test=True, say=print, pixels=True):
    t0 = time.time()
    warnings.filterwarnings("ignore")
    if pixels:
        marks.fill(section, say=say)
    H = S.Histories(section, say)
    bad = marks.Marks(section, H.frames, H.star) if pixels else None
    t = H.hours * 60
    T = t[-1] - t[0]
    F = [f for w in WIDTHS if w <= T / 3 for flat in (False, True) for f in [filters(t, w, flat)] if f]
    stars = np.where((H.mag > 16.3) & (H.mag < FAINTEST))[0]
    rng = np.random.default_rng(3)
    red = look(H, np.sort(rng.permutation(stars)[:BLOCK]), F, t, bad=bad)
    E = [e for a in range(0, len(stars), BLOCK) for e in look(H, stars[a:a + BLOCK], F, t, red, bad=bad)]
    E = pd.DataFrame(E)
    if len(E):
        E["passed"] = passed(E)
        for k, v in (("mag", H.mag), ("ra", H.ra), ("dec", H.dec), ("x", H.X[:, 0]), ("y", H.X[:, 1]), ("beside", H.beside)):
            E[k] = v[E.star]
        E["rise_pct"] = 100 * (10**(.4 * E.height) - 1)
        E["middle_utc"] = (pd.to_datetime(str(H.frames.time.values[0])) + pd.to_timedelta(E.center, unit="min")).dt.strftime("%Y-%m-%d %H:%M")
    E.to_csv(section.path("lensing.csv"), index=False)
    if test:                                        # events planted in the raw records of real stars, before any cleaning
        pick = np.sort(rng.choice(stars, min(4000, len(stars)), False))
        h, w = rng.choice((.02, .04, .08, .16, .4), len(pick)), rng.choice([a for a in (30., 60., 120., 240., 400.) if a <= T / 3], len(pick))
        c, flat = rng.uniform(t[0] + 1.2 * w, t[-1] - 1.2 * w), rng.random(len(pick)) < .5
        add = np.stack([-2.5 * np.log10(1 + a * (bump(t - d, b, 8.) if e else point(t - d, b))) for a, b, d, e in zip(h, w, c, flat)]).astype("f4")
        P = pd.DataFrame(dict(star=pick, mag=H.mag[pick], planted_pct=100 * h, planted_width=w, planted_center=c, flat=flat))
        G = pd.DataFrame([e for a in range(0, len(pick), BLOCK) for e in look(H, pick[a:a + BLOCK], F, t, red, add[a:a + BLOCK], bad) if e["way"] == "up"])
        P = P.merge(G, on="star", how="left")
        P["found"] = passed(P.assign(changing=P.changing.fillna(True).astype(bool))) & ((P.center - P.planted_center).abs() < .5 * P.planted_width)
        P.to_csv(section.path("lensing_planted.csv"), index=False)
    n = E[E.passed].way.value_counts().to_dict() if len(E) else {}
    with open(section.path("lensing.json"), "w") as f:
        json.dump(dict(stars=len(stars), pixels_left_out=pixels, images=len(t), hours=float(T / 60), passed=n, minutes=round((time.time() - t0) / 60, 1)), f)
    say(f"{len(stars):,} stars, passed: {n}, {(time.time() - t0) / 60:.1f} min")
    return E


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--folder", required=True)
    a.add_argument("--no-test", action="store_true")
    a = a.parse_args()
    from .measure import Section
    run(Section(a.folder), not a.no_test, lambda *x: print(*x, flush=True))
