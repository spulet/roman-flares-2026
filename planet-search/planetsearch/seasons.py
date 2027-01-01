"""Join two seasons. The same star usually falls on another detector when the telescope comes back turned, so stars are matched by
their place in the sky, after both seasons are tied to Gaia. A match that is not clear is left out rather than guessed.

    A, B = Season(folder), Season(folder)      sections that were measured and searched
    M = match(A, B)                            which star is which
    J = Joined(A, B, M)                        one brightness history per star, with both seasons on one clock
    returned(J, r)                             did a repeating dip found in one season come back in the other?"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import catalogs, season
from .measure import Section

REACH = .06            # farthest two positions of one star may be apart, arcseconds (half a pixel)
MOST_FAR, MOST_MAG = 4., 4.     # and in units of the usual scatter at that brightness: distance, brightness
LEAST_MAG = .10        # a brightness difference smaller than this is never held against a match
FOLD_STEP = .25        # trial cycles are this share of a dip's length apart at the far end


# ---------- where the stars are ----------

class Season:
    """One searched section: its stars, tied to Gaia, and its brightness histories when they are asked for."""

    def __init__(self, folder):
        self.section = Section(folder)
        z = np.load(self.section.path("searched.npz"))
        self.ra, self.dec, self.mag = z["ra"].astype(float), z["dec"].astype(float), z["mag"].astype(float)
        self.frames = pd.read_csv(self.section.path("frames_used.csv"), parse_dates=["time"])
        t = self.frames.time.iloc[0]
        known = catalogs.nearby(self.section, self.ra, self.dec, t.year + (t.dayofyear - 1) / 365.25)
        self.error = (np.nan, np.nan, 0) if isinstance(known["gaia"], str) else catalogs.position_error(self.ra, self.dec, self.mag, known["gaia"])
        if np.isfinite(self.error[0]):
            self.ra = self.ra - self.error[0] / 3600 / np.cos(np.radians(np.median(self.dec)))
            self.dec = self.dec - self.error[1] / 3600
        self._histories = None

    @property
    def histories(self):
        if self._histories is None:
            self._histories = season.Histories(self.section, lambda *x: None)
            if len(self._histories.mag) != len(self.mag):
                raise RuntimeError(f"{self.section.dir} was measured again after its search; search it again first")
        return self._histories


def _bend(u, deg=3):
    """Terms of a smooth surface; u runs from about -1 to 1."""
    return np.stack([u[:, 0]**i * u[:, 1]**j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def _by_mag(value, mag, at):
    """Usual size of `value` at each brightness (scatter around zero), smoothed over neighbors in brightness."""
    o = np.argsort(mag)
    n = max(len(o) // 40, 50)
    c = np.arange(n // 2, max(len(o) - n // 2, n // 2 + 1), max(n // 2, 1))
    m = np.array([np.median(mag[o[max(k - n // 2, 0):k + n // 2]]) for k in c])
    s = np.array([1.4826 * np.median(np.abs(value[o[max(k - n // 2, 0):k + n // 2]])) for k in c])
    return np.interp(at, m, s)


def match(A, B, shift=(0., 0.), fit=None):
    """Which star of B is each star of A? Returns one row per star of A that lies inside B's area.

    `why` is "" for a sure match. `shift` moves B on purpose, in arcseconds, to count how many matches are luck."""
    ra0, dec0 = np.median(B.ra), np.median(B.dec)
    p, q = catalogs.flat(A.ra, A.dec, ra0, dec0), catalogs.flat(B.ra, B.dec, ra0, dec0)
    if fit is None:            # take out what is left between the two maps: a smooth bend, and a step in brightness
        fit = _smooth_offset(p, q, A.mag, B.mag)
    c, dm, center, size = fit["c"], fit["dm"], fit["center"], fit["size"]
    p2 = p + _bend((p - center) / size) @ c + np.asarray(shift)
    t = cKDTree(q)
    # inside B's area: B has stars all around
    lo, hi = np.percentile(q, .1, 0), np.percentile(q, 99.9, 0)
    inside = ((p2 > lo) & (p2 < hi)).all(1) & (t.query(p2, k=3)[0][:, 2] < 6)
    a = np.where(inside)[0]
    d, j = t.query(p2[a], k=3, distance_upper_bound=.35)
    d2, i2 = cKDTree(p2).query(q, k=1)
    near = np.isfinite(d[:, 0])
    j0 = np.where(near, np.minimum(j[:, 0], len(q) - 1), 0)
    far = np.minimum(REACH, np.maximum(MOST_FAR * np.interp(A.mag[a], *fit["place"]), .012))
    off = B.mag[j0] - A.mag[a] - dm
    allowed = np.maximum(MOST_MAG * np.interp(A.mag[a], *fit["bright"]), LEAST_MAG)
    # another star that would do nearly as well: within reach and no more than a magnitude fainter than the best
    other = np.zeros(len(a), bool)
    for k in (1, 2):
        ok = np.isfinite(d[:, k])
        jk = np.where(ok, np.minimum(j[:, k], len(q) - 1), 0)
        other |= ok & (d[:, k] < REACH + far) & (B.mag[jk] - B.mag[j0] < 1)
    da, ja = cKDTree(p2).query(p2[a], k=2)
    other |= (da[:, 1] < REACH + far) & (A.mag[ja[:, 1]] - A.mag[a] < 1)
    why = np.where(~near, "no star there", np.where(i2[j0] != a, "another star is closer", np.where(d[:, 0] > far, "too far apart",
                   np.where(np.abs(off) > allowed, "brightness differs", np.where(other, "two stars fit", "")))))
    t = pd.DataFrame(dict(a=a, b=np.where(near, j0, -1), apart=np.where(near, d[:, 0], np.nan), mag=A.mag[a], mag_change=np.where(near, off, np.nan), why=why))
    t.attrs["fit"] = fit
    return t


def _smooth_offset(p, q, ma, mb):
    """The smooth difference between two maps of the same stars, from bright stars that stand alone."""
    bright = lambda m: m < np.nanquantile(m, .35)
    ia, ib = np.where(bright(ma))[0], np.where(bright(mb))[0]
    center, size = np.median(q, 0), max(np.ptp(q, 0).max() / 2, 1.)
    V = _bend((p[ia] - center) / size)
    t = cKDTree(q[ib])
    # first the shift that most pairs agree on, then a bend
    near = t.query_ball_point(p[ia], 1.)
    D = np.concatenate([q[ib][j] - p[i] for i, j in zip(ia, near) if j] or [np.zeros((0, 2))])
    if len(D) < 100:
        raise RuntimeError("the two sections have too few stars in common")
    h, ex, ey = np.histogram2d(*D.T, bins=np.arange(-1, 1.01, .02))
    k = np.unravel_index(h.argmax(), h.shape)
    c = np.zeros((V.shape[1], 2))
    c[0] = ex[k[0]] + .01, ey[k[1]] + .01
    for rad in (.10, .06, .04, .03):
        d, j = t.query(p[ia] + V @ c, distance_upper_bound=rad)
        g = np.isfinite(d)
        if g.sum() < 100:
            raise RuntimeError("the two maps could not be lined up")
        m = mb[ib][j[g]] - ma[ia[g]]
        w = np.abs(m - np.median(m)) < .3
        c = np.linalg.lstsq(V[g][w], q[ib][j[g]][w] - p[ia[g]][w], rcond=None)[0]
    dm = float(np.median(m[w]))
    # usual scatter in place and brightness at each magnitude, from all stars
    p2 = p + _bend((p - center) / size) @ c
    d, j = cKDTree(q).query(p2, distance_upper_bound=REACH)
    g = np.isfinite(d)
    m = mb[np.minimum(j, len(q) - 1)] - ma - dm
    g &= np.abs(m) < 1
    at = np.arange(15.5, 24.1, .25)
    return dict(c=c, dm=dm, center=center, size=size, used=int(w.sum()), place=(at, _by_mag(d[g], ma[g], at)), bright=(at, _by_mag(m[g], ma[g], at)))


def by_luck(A, B, M):
    """Share of stars that find a match when the map is moved on purpose by a few arcseconds: how often luck alone matches."""
    n = [(match(A, B, s, M.attrs["fit"]).why == "").mean() for s in ((3, 0), (-3, 0), (0, 3), (0, -3))]
    return float(np.mean(n))


# ---------- one history ----------

def light_delay(time, ra, dec):
    """Hours to add so that times are as seen from the Sun, good to about ten seconds. Light needs up to 8 minutes more or less over a year."""
    d = np.asarray((pd.to_datetime(time) - pd.Timestamp("2000-01-01T12:00")).dt.total_seconds() / 86400, float)
    g = np.radians(357.528 + .9856003 * d)
    lon = np.radians(280.46 + .9856474 * d + 1.915 * np.sin(g) + .02 * np.sin(2 * g))
    r, e = 1.00014 - .01671 * np.cos(g) - .00014 * np.cos(2 * g), np.radians(23.439)
    sun = np.c_[np.cos(lon), np.cos(e) * np.sin(lon), np.sin(e) * np.sin(lon)] * r[:, None]
    a, b = np.radians(ra), np.radians(dec)
    return -(sun @ np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])) * 499.005 / 3600


class Joined:
    """Histories of the matched stars. Each season keeps its own middle brightness at zero, because detectors do not read quite the same."""

    def __init__(self, A, B, M):
        self.A, self.B = A, B
        self.pairs = M[M.why == ""].reset_index(drop=True)
        self.zero = min(A.frames.time.iloc[0], B.frames.time.iloc[0])
        h = []
        for S in (A, B):
            t = S.histories.frames.time
            h.append((pd.to_datetime(t) - self.zero).dt.total_seconds().values / 3600 + light_delay(t, np.median(S.ra), np.median(S.dec)))
        self.hours, self.season = np.concatenate(h), np.repeat([0, 1], [len(x) for x in h])
        self.start = [x[0] for x in h]

    def block(self, k):
        """Histories of matched stars number k: larger = fainter."""
        q = self.pairs.iloc[k]
        return np.c_[self.A.histories.block(q.a.values), self.B.histories.block(q.b.values)]


def _depths(M, hours, cycles, middle, length):
    """Depth and strength of a dip repeating at every trial cycle from `middle`, for each star (rows of M)."""
    ok = np.isfinite(M)
    V = np.where(ok, M, 0)
    d, s = np.full((len(M), len(cycles)), np.nan), np.full((len(M), len(cycles)), np.nan)
    for i, p in enumerate(cycles):
        x = np.abs((hours - middle + p / 2) % p - p / 2)
        a, b = x <= .4 * length, (x > .65 * length)
        na, nb = ok[:, a].sum(1), ok[:, b].sum(1)
        g = (na >= 3) & (nb >= 10)
        with np.errstate(all="ignore"):
            d[g, i] = (V[:, a].sum(1) / na - V[:, b].sum(1) / nb)[g]
            s[g, i] = d[g, i] / np.sqrt(1 / na + 1 / nb)[g]
    return d, s


def returned(J, k, middle, length, cycle, found_in=0, others=400, seed=0):
    """Test a repeating dip found in one season on the other season's images, which had no part in finding it.

    k: number of the star in J.pairs. middle: hours after the first image of the season it was found in. Tries every cycle the first season allows and
    compares the best result with what the same trials give on other stars of about the same brightness."""
    mine, rest = J.season == found_in, J.season != found_in
    S = (J.A, J.B)[found_in]
    h1, h2 = J.hours[mine], J.hours[rest]
    middle = middle + h1[0]
    seen = np.unique(np.round((h1 - middle) / cycle)[np.abs((h1 - middle + cycle / 2) % cycle - cycle / 2) < length / 2])
    span = max(np.ptp(seen), 1)
    slack = .5 * length / span                                                # how far the first season lets the cycle be off
    turns = np.abs(h2 - middle).max() / cycle
    p = np.arange(cycle - slack, cycle + slack, FOLD_STEP * length / turns)
    m = J.pairs.mag.values
    o = np.argsort(np.abs(m - m[k]) + 99 * (np.arange(len(m)) == k))[:others * 2]
    o = np.sort(np.random.default_rng(seed).permutation(o)[:others])
    M = J.block(np.r_[k, o])
    d1, _ = _depths(M[:1, mine], h1, np.array([cycle]), middle, length)
    d, s = _depths(M[:, rest], h2, p, middle, length)
    noise = season._noise(M[:, rest], h2)
    s = s / noise[:, None]
    good = np.isfinite(s).any(1)
    if not good[0] or good.sum() < 50:
        return dict(result="not testable", trials=len(p))
    top = np.nanmax(np.where(np.isfinite(s), s, -np.inf), 1)
    i = int(np.nanargmax(np.where(np.isfinite(s[0]), s[0], -np.inf)))
    chance = float((1 + (top[1:][good[1:]] >= top[0]).sum()) / (1 + good[1:].sum()))
    ratio = float(d[0, i] / d1[0, 0]) if d1[0, 0] > 0 else np.nan
    # other cycles that fit as well: the gap between the seasons leaves several
    fits = np.isfinite(s[0]) & (s[0] > top[0] - 3) & (s[0] > 0)
    alike = int((np.diff(np.r_[0, fits.astype(int)]) == 1).sum())
    came = chance <= .02 and .5 < ratio < 2
    return dict(result="came back" if came else "did not come back" if top[0] < 5 else "unclear", cycle=float(p[i]), strength=float(top[0]), chance=chance,
                depth_first=float(d1[0, 0]), depth_ratio=ratio, trials=len(p), cycles_that_fit=alike)


def report(J, luck, say=print):
    q = J.pairs
    say(f"  {len(q):,} stars joined; typically {1000 * q.apart.median():.0f} thousandths of an arcsecond apart; about {100 * luck:.1f}% would match by luck")
    return dict(joined=len(q), apart=float(q.apart.median()), luck=luck, position_errors=[list(map(float, S.error)) for S in (J.A, J.B)])


def join(folder_a, folder_b, out=None, say=print):
    """Match two sections, test every repeating dip of each in the other, and save the tables."""
    A, B = Season(folder_a), Season(folder_b)
    if A.frames.time.iloc[0] > B.frames.time.iloc[0]:
        A, B = B, A
    M = match(A, B)
    say("  " + ", ".join(f"{k or 'joined'}: {v:,}" for k, v in M.why.value_counts().items()))
    J = Joined(A, B, M)
    info, rows = report(J, by_luck(A, B, M), say), []
    for n, (S, col) in enumerate(((A, "a"), (B, "b"))):
        r = pd.read_pickle(S.section.path("found.pkl"))
        r = r[np.isfinite(r.cycle)] if "cycle" in r else r.iloc[:0]
        place = pd.Series(J.pairs.index.values, index=J.pairs[col].values)
        for x in r.itertuples():
            if x.star not in place.index:
                rows.append(dict(found_in=n + 1, star=x.star, kind="dip" if x.d > 0 else "bump", result="star not joined"))
                continue
            flip = 1 if x.d > 0 else -1
            K = J if flip > 0 else _Flipped(J)
            rows.append(dict(found_in=n + 1, star=x.star, kind="dip" if x.d > 0 else "bump", strength_first=x.strength, cycle_first=x.cycle, **returned(K, int(place[x.star]), x.middle, x.length, x.cycle, n)))
    T = pd.DataFrame(rows)
    if out:
        import os
        os.makedirs(out, exist_ok=True)
        J.pairs.to_csv(os.path.join(out, "same_stars.csv"), index=False)
        T.to_csv(os.path.join(out, "repeats_in_the_other_season.csv"), index=False)
        json.dump(info, open(os.path.join(out, "join.json"), "w"), indent=1)
    return J, M, T


class _Flipped:
    """The same histories upside down, for the false-alarm check."""

    def __init__(self, J):
        self.J = J

    def __getattr__(self, n):
        return getattr(self.J, n)

    def block(self, k):
        return -self.J.block(k)
