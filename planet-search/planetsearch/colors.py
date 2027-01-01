"""How big is the star, and how big is whatever crossed it? Uses Roman's F087 and F213 images of the same stars.

A star's color says how hot it is and how much dust lies in front of it. Its brightness then gives its size, if it is known how far
away it is. Two answers are worked out: one for a star in the crowded center of the galaxy, one for an ordinary star nearer to us.
For a nearer star many sizes fit the same colors, so the size is a range, and "planet size possible" needs the whole range to be small.
The size of the object follows from the share of light it blocks. That size is a minimum: a dip of which the bottom was missed,
a glancing eclipse or extra light from a neighbor all make the object look smaller than it is."""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import archive
from .catalogs import flat
from .files import whole

BANDS = ("f087", "f146", "f213")
# Added to the magnitudes measured here to put them on the usual scale, from 612 stars also seen by the VVV survey (Minniti et al., 2010).
# The largest one is mostly light outside the small circle in which the search measures stars.
SCALE = {"f087": -.265, "f146": -.475, "f213": -.185}
# Ordinary stars by temperature: brightness in each band minus total brightness, how much one magnitude of dust at 1.6 microns
# dims each band (Pecaut & Mamajek 2013 colors; Roman sensitivity curves; dust as wavelength to the power -2.1), and size in Suns.
TABLE = np.load(os.path.join(os.path.dirname(__file__), "star_table.npy"))
TEMP, RADIUS = TABLE[0], TABLE[1]
BRIGHT = dict(zip(BANDS, TABLE[2:5]))
DUST = dict(zip(BANDS, TABLE[5:8]))
# How common ordinary stars are, per degree of temperature, near the Sun.
COMMON = ((2900, 3300, 3900, 4600, 5300, 5950, 7300, 7800), np.log([.2, .25, .06, .03, .03, .015, .003, .0015]))
CENTER = 8150.              # parsecs to the center of the galaxy
JUPITERS = 9.95             # Jupiter-sized planets across one Sun, by radius
PLANET = 2.0                # nothing larger than about 2 Jupiters is known to be a planet
TURNOFF = 5750.             # typical temperature of the center's stars at the brightness used to gauge the dust
NOTES = {"big": "too big for a planet", "planet": "planet size possible", "edge": "on the edge", "": "no size"}


@lru_cache(8)
def _color_exposures(program, detector):
    return {f: archive.exposures(program, f, detector) for f in ("f087", "f213")}


def exposures(program, detector, ra, dec, most=10, reach=420):
    """{band: star lists} of up to `most` color exposures per band whose picture overlaps this section."""
    out = {}
    for f, e in _color_exposures(program, detector).items():
        if len(e):
            d = np.hypot((e.ra - ra) * np.cos(np.radians(dec)), e.dec - dec) * 3600
            e = e[d < reach].iloc[np.argsort(d[d < reach].values, kind="stable")]
            e = e.iloc[:most] if len(e) <= 3 * most else e.iloc[np.linspace(0, len(e) // 2, most).astype(int)]
            out[f] = [archive.keys_for(program, x, detector, f)[1] for x in e.exposure]
    return out


def match(X, mag, q, reach=4.):
    """For each star measured here, the row of the same star in a star list; -1 if none. X, q: east and north in arcseconds."""
    out = np.full(len(X), -1)
    b = np.argsort(mag)[:12000]
    n = [i for i in cKDTree(X[b]).query_ball_point(q[:: max(1, len(q) // 6000)], reach)]
    V = [q[:: max(1, len(q) // 6000)][i] - X[b][j] for i, j in enumerate(n) if j]
    if not V:
        return out
    V = np.concatenate(V)
    h, ex, ey = np.histogram2d(*V.T, bins=np.arange(-reach, reach + .01, .1))
    k = np.unravel_index(h.argmax(), h.shape)
    if h[k] < 8 * max(np.median(h), 1):
        return out
    s = np.array([ex[k[0]], ey[k[1]]]) + .05
    for r in (.15, .1, .08):
        s = np.median(V[np.hypot(*(V - s).T) < r], 0)
    d, j = cKDTree(q).query(X + s, distance_upper_bound=.06)
    out[np.isfinite(d)] = j[np.isfinite(d)]
    return out


def measure(X, mag, keys, r0, d0, threads=5):
    """Average magnitude of every star over the given star lists, and its uncertainty."""
    def one(k):
        try:
            c = archive.read_list(k, want=["ra_psf", "dec_psf", "psf_flux", "x_psf", "y_psf"])
        except archive.Missing:
            return None
        i = match(X, mag, flat(c["ra_psf"], c["dec_psf"], r0, d0))
        return np.where(i >= 0, 31.4 - 2.5 * np.log10(c["psf_flux"][i]), np.nan).astype("f4") if (i >= 0).sum() > 2000 else None
    with ThreadPoolExecutor(threads) as ex:
        M = [m for m in ex.map(one, keys) if m is not None]
    if len(M) < 2:
        return np.full(len(X), np.nan, "f4"), np.full(len(X), np.nan, "f4"), len(M)
    M = np.array(M)
    n = np.isfinite(M).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.where(n >= 2, np.nanmedian(M, 0), np.nan)
        s = 1.48 * np.nanmedian(abs(M - m), 0) / np.sqrt(np.maximum(n, 1))
    return m, np.hypot(s, .03), len(M)


def dust(X, w, z, at, near=250):
    """Dust in front of the center of the galaxy at the places `at`, as magnitudes at 1.6 microns, from its commonest stars."""
    c = z - w
    common = (w > 18.4) & (w < 19.6)
    g = np.isfinite(c) & common
    if g.sum() < 2000:
        return np.full(len(at), np.nan)
    _, i = cKDTree(X[g]).query(at, k=near)
    r = np.nanmedian(c[g][i], 1)
    # At the very center the dust hides most stars in F087. The few left are in front of it and say nothing about the rest.
    _, i = cKDTree(X[common]).query(at, k=near)
    r[np.isfinite(c[common][i]).mean(1) < .7] = np.nan
    p = lambda b: np.interp(TURNOFF, TEMP, BRIGHT[b])
    q = lambda b: np.interp(TURNOFF, TEMP, DUST[b])
    return np.clip((r - (p("f087") - p("f146"))) / (q("f087") - q("f146")), .02, None)


def size(w, z, ez, k, ek, A):
    """Star size in Suns if it is (a) at the center or (b) an ordinary star nearer to us, and how well the colors fit each.
    The fit of (b) counts young stars only, behind a likely share of the dust: otherwise almost any color would fit a nearer star."""
    m = {"f146": w, "f087": z, "f213": k}
    err = {"f087": np.hypot(ez, .10), "f213": np.hypot(ek, .10)}

    def fit(a, dm):         # colors for every temperature, given dust and distance
        x = 0.
        for b in ("f087", "f213"):
            if np.isfinite(m[b]):
                model = (BRIGHT[b] - BRIGHT["f146"]) + a * (DUST[b] - DUST["f146"])
                x = x + ((m[b] - w - model) / err[b]) ** 2
        return x
    bol = w - 5 * np.log10(CENTER / 10) - A * DUST["f146"] - BRIGHT["f146"]
    Ra = 10 ** ((4.74 - bol) / 5) * (5772 / TEMP) ** 2
    p = (TEMP > 4000) & (TEMP < 7000)
    x = fit(A, 0) + ((TEMP - 5600) / 600) ** 2 * .5         # old stars: few are hot
    x = np.where(p, x, np.inf)
    a = int(np.argmin(x))
    good = x < x[a] + 1
    # Nearer stars: a red dwarf close by and a warmer star far off behind part of the dust can have the same two colors.
    # So every temperature, distance, amount of dust and age is weighed, by its fit and by how many such stars lie along the way.
    dm = np.linspace(3.5, 14.2, 72)[:, None, None, None]    # 50 to 7,000 parsecs
    d = 10 ** (dm / 5 + 1)
    part = np.linspace(0, 1, 21)[:, None, None]             # share of the dust that lies in front of the star
    old = np.array([0, .4, .8, 1.2])[:, None]               # magnitudes brighter than a young star of this temperature
    own = 4.74 - 5 * np.log10(RADIUS * (TEMP / 5772) ** 2) - old
    y = ((w - (own + BRIGHT["f146"] + dm + part * A * DUST["f146"])) / .25) ** 2 + fit(part * A, dm)
    aged = np.where((TEMP > 4800) & (TEMP < 6600), 1., 0) * np.array([0, .2, .1, .07])[:, None] + (old == 0)
    # More sky at larger distance, but fewer stars than that alone gives. The 3,200 and 6,000 parsecs were set so that the average
    # distances agree with Gaia's for 2,524 stars in 11 sections, and checked on sections that were not used to set them.
    rise = 3 * dm * np.log(10) / 5 - d / 3200
    odd = ((part - np.minimum(d / 6000, 1)) / .3) ** 2       # dust that does not suit the distance
    weight = np.exp(-(y - y.min() + odd) / 2 + rise - rise.max()) * aged * np.exp(np.interp(TEMP, *COMMON))
    size_ = np.broadcast_to(RADIUS * 10 ** (old / 5), y.shape).ravel()
    o = np.argsort(size_)
    q = np.cumsum(weight.ravel()[o])
    near_lo, near, near_hi = size_[o][np.searchsorted(q, np.array([.025, .5, .975]) * q[-1])]
    return dict(center=Ra[a], center_lo=Ra[good].min() * .87, center_hi=Ra[good].max() * 1.13, center_misfit=float(fit(A, 0)[a]),
                near=float(near), near_lo=float(near_lo) * .9, near_hi=float(near_hi) * 1.1, near_misfit=float((y + odd)[:, :, 0].min()))


def judge(s, depth):
    """Which distance the color prefers, and the least size of the object, in Jupiters."""
    # Far more stars lie at the center than in front of it, so the color must clearly prefer the nearer answer.
    if s["center_misfit"] - s["near_misfit"] > 6:
        where, lo, mid, hi = "nearer to us", s["near_lo"], s["near"], s["near_hi"]
    elif s["center_misfit"] - s["near_misfit"] > 2:
        where, lo, mid, hi = "unclear", min(s["near_lo"], s["center_lo"]), s["center"], max(s["near_hi"], s["center_hi"])
    else:
        where, lo, mid, hi = "center", s["center_lo"], s["center"], s["center_hi"]
    f = np.sqrt(np.clip(depth, 0, 1)) * JUPITERS
    note = NOTES["big" if lo * f > PLANET else "planet" if hi * f < PLANET else "edge"]
    return where, mid, lo, hi, mid * f, lo * f, hi * f, note


COLUMNS = ["size_note", "object_size_jupiters", "object_size_from", "object_size_to", "star_size_suns", "star_place"]


def add(section, D, c, say=print):
    """Add the size columns to a table of finds. A star without a color gets the note "no size"."""
    c = c.copy()
    c["size_note"], c["star_place"] = NOTES[""], ""
    for k in COLUMNS[1:5]:
        c[k] = np.nan
    r0, d0 = float(np.median(D["ra"])), float(np.median(D["dec"]))
    if not len(c) or np.hypot((r0 - 266.4) * .87, d0 + 29.) > 8:      # the dust and distance used here only hold near the galaxy's center
        return c
    X, f = flat(D["ra"], D["dec"], r0, d0), section.path("colors.npz")
    if os.path.exists(f) and len(np.load(f)["f087"]) == len(X):
        m = dict(np.load(f))
    else:
        keys = exposures(section.info["program"], section.info["detector"], r0, d0)
        m = {}
        for b in ("f087", "f213"):
            m[b], m["e" + b], n = measure(X, D["mag"], keys.get(b, []), r0, d0)
            say(f"  {b} color from {n} images for {int(np.isfinite(m[b]).sum()):,} stars")
        if np.isfinite(m["f087"]).any():
            with whole(f) as part:
                np.savez(part, **m)
    i = c.star.values.astype(int)
    w, z, k = D["mag"] + SCALE["f146"], m["f087"] + SCALE["f087"], m["f213"] + SCALE["f213"]
    A = dust(X, w, z, X[i])
    for row, j, a, depth in zip(c.index, i, A, c.depth_pct / 100):
        if np.isfinite(z[j]) and np.isfinite(a):
            where, star, _, _, obj, lo, hi, note = judge(size(w[j], z[j], m["ef087"][j], k[j], m["ef213"][j], a), depth)
            c.loc[row, COLUMNS] = [note, round(obj, 2), round(lo, 2), round(hi, 2), round(star, 2), where]
    return c
