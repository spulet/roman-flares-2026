"""Dip search for short data sets that look at each star in a few separate visits (such as September 2026).

Two rules run side by side, because each finds dips that the other misses:
  rule 1  a dip must be six times the noise, and every image in it must agree
  rule 2  a scoring rule tuned on dips added to real stars; it also allows dips cut off by the start or end of the watch
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .clean import nmed, scatter
from .measure import poly

BANDS = [(16.3, 18.4), (18.4, 19.2), (19.2, 19.8), (19.8, 22)]
RULE2 = json.load(open(os.path.join(os.path.dirname(__file__), "dip_rule.json")))


class Layout:
    """Which images belong to one visit, and which visits put a star on the same camera pixels."""

    def __init__(self, hours, maps=None):
        self.hours = np.asarray(hours, float) - float(hours[0])
        gap = np.diff(self.hours)
        self.visit = np.r_[0, np.cumsum(gap > max(5 * np.median(gap), .1))] if len(gap) else np.zeros(1, int)
        self.n = int(self.visit.max()) + 1
        self.size = np.bincount(self.visit)
        self.length = np.array([np.ptp(self.hours[self.visit == v]) for v in range(self.n)])
        self.season = bool(self.length.max() >= 3)      # one long unbroken watch: use the other search
        p = np.zeros((self.n, 2)) if maps is None else np.array([np.nanmedian((poly([2044.], [2044.]) @ maps[self.visit == v]).reshape(-1, 2), 0) for v in range(self.n)])
        d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, 99)
        self.partner = np.array([int(np.argmin(d[v])) if d[v].min() < 1 else -1 for v in range(self.n)]) if self.n > 1 else np.array([-1])

    def means(self, P):
        return np.stack([np.nanmean(P[:, self.visit == v], 1) for v in range(self.n)], 1)

    def inside(self, a, L):
        """Images inside a dip that starts at visit a and lasts L visits; arrays allowed."""
        a, L = np.atleast_1d(a), np.atleast_1d(L)
        return (self.visit[None] >= a[:, None]) & (self.visit[None] < (a + L)[:, None])


# ---------- changing stars ----------

def _waves_fit(R, t, freqs, harmonics=2):
    ok = np.isfinite(R).astype("f8")
    Y = np.where(ok > 0, R, 0).astype("f8")
    Y = (Y - (Y.sum(1) / ok.sum(1))[:, None]) * ok
    s0, best = (Y**2).sum(1), np.zeros(len(R))
    which = np.zeros(len(R), int)
    for a, f in enumerate(freqs):
        B = np.stack([np.ones_like(t)] + [g(2 * np.pi * (h + 1) * f * t) for h in range(harmonics) for g in (np.cos, np.sin)], 1)
        M = np.einsum("nt,ta,tb->nab", ok, B, B) + 1e-6 * np.eye(B.shape[1])
        v = Y @ B
        p = (v * np.linalg.solve(M, v[..., None])[..., 0]).sum(1) / s0
        u = p > best
        best[u], which[u] = p[u], a
    return best, freqs[which]


def _one_dip(b):
    """How level a star is outside its best single dip or bump, as a share of the depth, and that depth.

    With only ten visits a single dip also fits a smooth wave, so level stars must not be thrown out as changing ones."""
    n, nv = b.shape
    even, drop = np.full(n, np.inf), np.zeros(n)
    for L in range(1, nv // 2 + 1):
        for a in range(nv - L + 1):
            w = np.zeros(nv, bool)
            w[a:a + L] = True
            out = b[:, ~w]
            d = b[:, w].mean(1) - out.mean(1)
            s = out.std(1) / np.maximum(np.abs(d), 1e-9)
            even = np.fmin(even, s)             # stars with a missing visit never qualify
            k = (s < .1) & (np.abs(d) > np.abs(drop))
            drop[k] = d[k]
    return even, drop


def changing_stars(D, lay):
    """Stars whose brightness changes smoothly by more than the camera's own effects, in both circle sizes."""
    b, s = lay.means(D["big"]), lay.means(D["small"])
    x, y = b - np.nanmean(b, 1)[:, None], s - np.nanmean(s, 1)[:, None]
    sd = np.nanstd(b, 1)
    use = np.where(D["beside"], np.nan, sd) if "beside" in D else sd
    floor = pd.Series(use).groupby(np.round(D["mag"] * 2)).transform("median").values
    big = (sd > 3 * floor) & (sd > .006)
    corr = np.nansum(x * y, 1) / np.sqrt(np.nansum(x * x, 1) * np.nansum(y * y, 1))
    ratio = np.nansum(x * y, 1) / np.nansum(x * x, 1)
    fit, freq = np.zeros(len(sd)), np.zeros(len(sd))
    i = np.where(big)[0]
    if len(i):
        fit[i], freq[i] = _waves_fit(D["big"][i], lay.hours, np.arange(1 / 12, 2.2, .03))
    strict = big & (corr > .9) & (ratio > .6) & (ratio < 1.6) & (fit > .85)
    loose = big & (corr > .6) & (ratio > .5) & (ratio < 2) & (fit > .93)
    even, drop = np.full(len(sd), np.inf), np.zeros(len(sd))
    even[i], drop[i] = _one_dip(b[i])
    return pd.DataFrame(dict(changing=strict | loose, check=np.where(strict, "strict", "looser"), amount=sd, fit=fit,
                             dip_shaped=even < .1, small_dip=(even < .1) & (np.abs(drop) < .09),
                             cycle_hours=np.where(freq > 0, 1 / np.where(freq > 0, freq, 1), np.nan)))


# ---------- the two dip rules ----------

def _noise(P, lay):
    d = np.stack([P[:, k + 1] - P[:, k] for k in range(P.shape[1] - 1) if lay.visit[k] == lay.visit[k + 1]], 1) / 2**.5
    return 1.4826 * nmed(np.abs(d))


def _boxes(b, sb, windows):
    """Best single box-shaped dip or bump for every star: window number, depth (+ = dip), strength."""
    n, nv = b.shape
    W = 1 / sb**2
    best = np.zeros((n, 3))
    for i, (a, L) in enumerate(windows):
        g = np.zeros(nv)
        g[a:a + L] = 1
        s1 = (b * W * g).sum(1) / (W * g).sum(1)
        s0 = (b * W * (1 - g)).sum(1) / (W * (1 - g)).sum(1)
        chi = ((b - s0[:, None])**2 * W * (1 - g)).sum(1) / (nv - 1 - L)
        er = np.sqrt((1 / (W * g).sum(1) + 1 / (W * (1 - g)).sum(1)) * np.maximum(chi, 1))
        s = (s1 - s0) / er
        u = np.abs(s) > np.abs(best[:, 2])
        best[u] = np.c_[np.full(u.sum(), i), (s1 - s0)[u], s[u]]
    return best


def _every_image(P, lay, a, L, d):
    """Rule 1's image test: every image in the dip is more than half as deep, and almost none outside is."""
    inn, f = lay.inside(a, L), np.isfinite(P)
    s = np.sign(d)[:, None]
    h = s * (P - nmed(np.where(inn, np.nan, P))[:, None]) > .5 * np.abs(d)[:, None]
    n = (inn & f).sum(1)
    return ((h & inn).sum(1) >= .99 * n) & (n >= 4) & ((h & ~inn).sum(1) < .08 * (~inn & f).sum(1))


def _typical_image(P, lay, a, L, d):
    """Rule 2's image test: the dip must survive losing its best image, and each visit must agree."""
    inn, s, ad = lay.inside(a, L), np.sign(d)[:, None], np.abs(d)
    x = s * (P - nmed(np.where(inn, np.nan, P))[:, None])
    xi = np.where(inn, x, np.nan)
    n = np.isfinite(xi).sum(1)
    left = (np.nansum(xi, 1) - np.nanmax(xi, 1)) / np.maximum(n - 1, 1)
    vm = lay.means(x)
    v = np.arange(lay.n)[None]
    iv = (v >= a[:, None]) & (v < (a + L)[:, None])
    return (left > .6 * ad) & (nmed(xi) > .6 * ad) & (np.nanmin(np.where(iv, vm, np.nan), 1) > .4 * ad) & (np.nanmax(np.where(iv, np.nan, vm), 1) < .5 * ad) & (n >= 4)


def _score(r, lay, b, nb, mag):
    """Rule 2's score. Above zero passes."""
    k, a, L, d = r.k.values, r.a.values, r.L.values, r.d.values
    v, p = np.arange(lay.n)[None], lay.partner
    iv = (v >= a[:, None]) & (v < (a + L)[:, None])
    use = iv & ~iv[:, p] & (p >= 0)[None]
    size = lay.size
    e2 = np.where(use, np.maximum(nb[k], .003)[:, None]**2 * (1 / size + 1 / size[p]) + 2 * .0015**2, np.nan)
    W = 1 / e2
    dp = np.nansum(np.where(use, b[k] - b[k][:, p], np.nan) * W, 1) / np.nansum(W, 1)
    has = use.any(1)
    dpair = np.where(has, dp / d, 1.)
    spair = np.where(has, np.abs(dp) * np.sign(dp * d) * np.sqrt(np.nansum(W, 1)), 0.)
    osd = np.clip(np.nanstd(np.where(iv, np.nan, b[k]), 1) / np.abs(d), 0, .5)
    s, sp, ld, lm = np.abs(r.s.values), np.clip(spair, -5, 40), np.log(np.abs(d)), mag[k] - 19.5
    h = has.astype(float)
    B = np.c_[np.log(s), np.log(s)**2, osd, osd**2, h, h * np.sign(sp) * np.log1p(np.abs(sp)), h * np.clip(dpair - 1, -1, 1)**2,
              ld, ld**2, lm, lm**2, np.log(nb[k]), osd * np.log(s)]
    where = {tuple(w): i for i, w in enumerate(RULE2["windows"])}
    O = np.zeros((len(k), len(where)))
    O[np.arange(len(k)), [where[int(x), int(y)] for x, y in zip(a, L)]] = 1
    out = []
    for m, c in (("deep", "cut_deep"), ("shallow", "cut_shallow")):
        w, mu, sd = (np.array(x) for x in RULE2[m])
        out.append(np.c_[np.ones(len(B)), (B - mu) / sd, O] @ w - RULE2[c])
    return np.maximum(*out)


def neighbour_share(P, mag, tree, k, inn, d, reach=14, trust=None):
    """Largest share of the lost light that one neighbor's own change could explain. Only neighbors marked in `trust` count, if given."""
    q = np.array([j for j in tree.query_ball_point(tree.data[k], reach) if j != k and (trust is None or trust[j])], int)
    if not len(q):
        return 0.
    f = (np.nanmean(P[q][:, inn], 1) - np.nanmean(P[q][:, ~inn], 1)) * 10**(-.4 * (mag[q] - mag[k])) / d
    return float(np.nanmax(np.where(np.isfinite(f), f, -9)))


class Searcher:
    """Holds one section's cleaned histories ready to search; the same code searches real and planted dips."""

    def __init__(self, D, lay, skip=None):
        P, m = D["big"], D["mag"]
        self.D, self.lay, self.P, self.m = D, lay, P, m
        self.nb, w = _noise(P, lay), scatter(P)
        self.steady = w < np.where(m < 19.2, .009, .012)
        self.quiet = self.nb < np.where(m < 19.2, .010, .0135)
        self.tree = cKDTree(D["X"])
        self.b = lay.means(P)
        full = np.isfinite(self.b).all(1)
        self.trust = ~D["beside"] if "beside" in D else np.ones(len(m), bool)      # light spilled from an overexposed star can look like a change
        ref = np.where(self.steady & full & self.trust)[0]
        near = cKDTree(D["X"][ref]).query(D["X"], k=min(41, len(ref)))[1][:, 1:]
        Z = self.b - np.nanmedian(self.b, 1)[:, None]
        self.local = np.concatenate([np.median(Z[ref][near[a:a + 20000]], 1) for a in range(0, len(Z), 20000)])
        self.ok = np.where(self.quiet & (m > 16.3) & full & ~(np.zeros(len(m), bool) if skip is None else skip))[0]

    def search(self, I=None, add=None, flip=False):
        """Dips (and bumps) among stars I, with `add` (planted dips, in magnitudes) on top if given."""
        I = self.ok if I is None else I
        lay, P = self.lay, self.P[I] if add is None else self.P[I] + add
        b = self.b[I] if add is None else self.b[I] + lay.means(add)
        b = b - np.median(b, 1)[:, None] - self.local[I]
        nb = self.nb[I] if add is None else _noise(P, lay)
        w = scatter(P)
        m = self.m[I]
        steady, quiet = w < np.where(m < 19.2, .009, .012), nb < np.where(m < 19.2, .010, .0135)
        sb = np.sqrt(np.maximum(nb, .003)[:, None]**2 / lay.size + .0015**2)
        out, nv = [], lay.n
        longest = min(5, nv - 3)
        for rule in (1, 2):
            if rule == 1:
                win = [(a, L) for L in range(1, min(5, nv - 1)) for a in range(1, nv - L)]
            else:
                if nv != 10:        # rule 2 was tuned on ten visits and has no meaning elsewhere
                    continue
                win = [(a, L) for L in range(1, longest + 1) for a in range(0, nv + 1 - L)]
            B = _boxes(b, sb, win)
            a, L = np.array(win)[B[:, 0].astype(int)].T
            k = np.where((np.abs(B[:, 2]) > (6 if rule == 1 else 5)) & ((L >= 2) | (lay.size[a] >= 4)) & (steady if rule == 1 else quiet))[0]
            if not len(k):
                continue
            t = (_every_image if rule == 1 else _typical_image)(P[k], lay, a[k], L[k], B[k, 1])
            k = k[t]
            r = pd.DataFrame(dict(rule=rule, k=k, a=a[k], L=L[k], d=B[k, 1], s=B[k, 2]))
            if rule == 2 and len(r):
                r = r[_score(r, lay, b, nb, m) > 0]
            out.append(r)
        r = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["rule", "k", "a", "L", "d", "s"])
        if add is None and len(r):
            share = np.array([neighbour_share(self.P, self.m, self.tree, I[q.k], lay.inside(q.a, q.L)[0], q.d, trust=self.trust) for q in r.itertuples()])
            r = r[~(share > .4)]
        r["row"] = r.k                       # place in I
        r["star"] = I[r.k.values.astype(int)]
        return r.drop(columns="k")


def hint(P, lay):
    """Strongest dip and bump of badly measured stars, judged by each star's own scatter."""
    b = lay.means(P)
    b = b - nmed(b)[:, None]
    noise = np.nan_to_num(_noise(P, lay), nan=9.)
    sb = np.sqrt(np.maximum(noise, .003)[:, None]**2 / lay.size + .0015**2)
    whole = np.isfinite(b).all(1)
    B = _boxes(np.nan_to_num(b), sb, [(a, L) for L in range(1, max(2, min(5, lay.n - 3) + 1)) for a in range(0, lay.n + 1 - L) if L > 1 or lay.size[a] >= 4])
    s = np.where(whole, B[:, 2], 0)
    return (np.maximum(s, 0), B[:, 1]), (np.maximum(-s, 0), B[:, 1])


def merge_rules(r):
    """One row per star: rule 1's window when both rules fire."""
    if not len(r):
        return r.assign(rules="")
    g = r.sort_values("rule").groupby("star", sort=False)
    out = g.first()
    out["rules"] = g.rule.agg(lambda x: "+".join(str(v) for v in sorted(set(x))))
    return out.reset_index()


def planted(lay, n, rng):
    """Dips of 0.7 to 7% lasting 1 to 4 hours at any time, including ones partly outside the watch."""
    depth, hours = np.exp(rng.uniform(np.log(.007), np.log(.07), n)), rng.choice([1., 2., 3., 4.], n)
    x = np.abs(lay.hours[None] - rng.uniform(0, lay.hours.max(), n)[:, None]) / (hours[:, None] / 2)
    return (-2.5 * np.log10(1 - depth[:, None] * np.clip((1 - x) / .2, 0, 1))).astype("f4"), depth, hours


def recovery(S, n=24000, seed=1):
    rng = np.random.default_rng(seed)
    I = rng.choice(S.ok, min(n, len(S.ok)), False)
    add, depth, hours = planted(S.lay, len(I), rng)
    r = S.search(I, add)
    r = r[r.d > 0]
    e = [.007, .01, .015, .02, .03, .05, .07]
    one, both = np.isin(np.arange(len(I)), r[r.rule == 1].row), np.isin(np.arange(len(I)), r.row)
    return pd.DataFrame([dict(depth_from_pct=100 * a, depth_to_pct=100 * b, planted=int(g.sum()), rule1_pct=round(100 * one[g].mean(), 1),
                              both_rules_pct=round(100 * both[g].mean(), 1)) for a, b in zip(e[:-1], e[1:]) for g in [(depth >= a) & (depth < b)]])
