"""Remove the camera's own brightness changes from the measured histories."""
import warnings

import numpy as np
from scipy.spatial import cKDTree

from .archive import SIZE as N
from .measure import poly

warnings.filterwarnings("ignore", "All-NaN|Mean of empty|Degrees of freedom|invalid value")
ZERO = 31.4                 # turns the archive's flux unit (nJy) into magnitudes
MAG_BANDS = [15, 17.2, 17.8, 18.4, 18.8, 19.2, 19.7, 20.2, 21]


def nmed(a, axis=1):
    """Median that ignores gaps, much faster than numpy's."""
    a = np.asarray(a, "f4")
    a = np.sort(a if axis == 1 else a.T, 1)
    n = np.isfinite(a).sum(1)
    r = np.arange(len(a))
    return np.where(n > 0, (a[r, np.maximum((n - 1) // 2, 0)] + a[r, np.minimum(n // 2, a.shape[1] - 1)]) / 2, np.nan)


def scatter(a):
    return 1.4826 * nmed(np.abs(a - nmed(a)[:, None]))


def zero_points(L, X, rounds=3, fit=None):
    """Take out each image's overall brightness offset, allowed to vary smoothly over the detector.
    It is fitted to the brighter, steadier stars, among those marked in `fit` if given."""
    L = L.astype("f4").copy()
    med = nmed(L)
    fit = np.ones(len(L), bool) if fit is None else fit
    bright = fit & (med < np.nanquantile(med[fit], .45))
    B = poly(*X.T).astype("f4")
    s = None
    for _ in range(rounds):
        use = bright if s is None else bright & (s < np.nanquantile(s[bright], .6))
        for k in range(L.shape[1]):
            r = L[:, k] - med
            g = use & np.isfinite(r)
            if g.sum() < 100:
                L[:, k] = np.nan
                continue
            for _ in range(4):
                c = np.linalg.lstsq(B[g], r[g], rcond=None)[0]
                z = r - B @ c
                g = g & (np.abs(z) < 4 * 1.4826 * np.median(np.abs(z[g])))
            L[:, k] -= B @ c
        med = nmed(L)
        s = 1.4826 * nmed(np.abs(L - med[:, None]))
    return L, med, s


def _waves(p, n=2):
    a, b, o = 2 * np.pi * p[..., 0], 2 * np.pi * p[..., 1], []
    for i in range(n + 1):
        for k in range(-n, n + 1):
            if (i == 0 and k <= 0) or i + abs(k) > n:
                continue
            o += [np.cos(i * a + k * b), np.sin(i * a + k * b)]
    return np.stack(o, -1)


def pixel_phase(M, med, s, mag, X, maps, most=3000, fit=None):
    """Correct for where in a pixel each star's center falls. Fitted separately in bands of brightness."""
    out = M.copy()
    B = poly(*X.T)
    rng = np.random.default_rng(0)
    step = max(1, M.shape[1] // 150)            # with thousands of images a sample is enough to fit
    full = np.isfinite(M).sum(1) >= .8 * M.shape[1]
    for lo, hi in zip(MAG_BANDS[:-1], MAG_BANDS[1:]):
        band = (mag >= lo) & (mag < hi)
        own = band if fit is None else band & fit
        if own.sum() < 300:
            continue
        g = np.where(own & full & (s < np.nanquantile(s[own], .7)))[0]
        if len(g) < 200:
            continue
        if M.shape[1] > 150:
            g = rng.permutation(g)[:most]
        k = np.arange(0, M.shape[1], step)
        F = _waves(np.einsum("ij,kjl->ikl", B[g], maps[k]))
        R = M[np.ix_(g, k)] - med[g, None]
        ok = np.isfinite(R) & np.isfinite(F).all(-1)
        n = np.maximum(ok.sum(1), 1)
        F0 = np.where(ok[..., None], F, 0).sum(1, keepdims=True) / n[:, None, None]
        R0 = np.where(ok, R, 0).sum(1, keepdims=True) / n[:, None]
        a, b = (F - F0)[ok], (R - R0)[ok].astype("f8")
        q = np.abs(b) < .03
        for _ in range(3):
            c = np.linalg.lstsq(a[q], b[q], rcond=None)[0]
            e = b - a @ c
            q = np.abs(e) < 3.5 * 1.4826 * np.median(np.abs(e))
        i = np.where(band)[0]
        for a_ in range(0, M.shape[1], 40):     # apply in slices of images to limit memory
            j = np.arange(a_, min(a_ + 40, M.shape[1]))
            out[np.ix_(i, j)] -= (_waves(np.einsum("ij,kjl->ikl", B[i], maps[j])) @ c).astype("f4")
    return out


def pick_frames(fr, P, mag):
    """Images to leave out: unusable, or much noisier than the rest, or the first after a long pause."""
    bad = (fr.problem.values != "") | ~np.isfinite(P).any(0)
    t = fr.hours.values.astype(float)
    if len(t) > 5:
        bad |= np.r_[True, np.diff(t) > 24]
    ref = (mag > 17) & (mag < 19)
    fs = 1.4826 * nmed(np.abs(P[ref] - nmed(P[ref])[:, None]), 0)
    seen = np.isfinite(P[ref]).mean(0)
    return bad | ~(fs < 2 * np.nanmedian(fs)) | (seen < .7 * np.nanmedian(seen))


def clean(section, say=print):
    """Cleaned histories of one section, in magnitudes around each star's middle brightness (larger = fainter)."""
    z = np.load(section.path("stars.npz"))
    fr, F, sat, maps = section.light()
    X, bg = z["X"], z["bg"]
    with np.errstate(all="ignore"):
        L = -2.5 * np.log10(np.where(F > 0, F, np.nan)).astype("f4")
    # put magnitudes on the archive's scale using stars in its own list
    raw = nmed(L[0])
    d, i = cKDTree(np.c_[z["ref_x"], z["ref_y"]]).query(X, distance_upper_bound=.7)
    g = np.isfinite(d)
    cat = np.full(len(X), np.nan)
    with np.errstate(all="ignore"):
        cat[g] = ZERO - 2.5 * np.log10(z["ref_aper"][i[g]])
    g &= np.isfinite(cat) & (cat > 16.5) & (cat < 18.5)
    mag = raw + np.nanmedian(cat[g] - raw[g])
    listed = np.isfinite(cKDTree(np.c_[z["ref_x"], z["ref_y"]]).query(X, distance_upper_bound=.8)[0])
    # leave out false stars made by overexposed cores, and the detector's edge. Stars right beside an overexposed one are searched
    # with a note: half of them turn out steady. They come last, and nothing is calibrated on them.
    sf = sat.mean(1)
    core = ~listed & (((sf > .3) & (mag > 17.2)) | (mag < 16))
    near = np.isfinite(cKDTree(X[core]).query(X, distance_upper_bound=10)[0]) if core.any() else np.zeros(len(X), bool)
    keep = ~core & (X.min(1) > 30) & (X.max(1) < N - 30) & np.isfinite(mag)
    keep &= np.isfinite(L[1]).mean(1) > .5
    keep = np.r_[np.where(keep & ~near)[0], np.where(keep & near)[0]]
    own = ~near[keep]
    P, med, s = zero_points(L[1][keep], X[keep], fit=own)
    bad = pick_frames(fr, P[own], mag[keep][own])
    if bad.any():
        say(f"  left out {bad.sum()} of {len(bad)} images")
    use = ~bad
    out = dict(frames=fr[use].reset_index(drop=True), X=X[keep], ra=z["ra"][keep], dec=z["dec"][keep], mag=mag[keep], sat=sf[keep],
               listed=listed[keep], star=keep, beside=~own, maps=maps[use], bg=bg[keep])
    from . import leftout
    out["left"] = leftout.dropped(X, z["ra"], z["dec"], mag, core, np.isfinite(L[1]).mean(1) > .5)
    r = out["left"].row.values
    for name, a in (("big", 1), ("small", 0)):
        L0 = L[a][keep][:, use]
        M, med, s = zero_points(L0, X[keep], fit=own)
        if name == "big":       # stars left out get the same correction, for the list of badly measured stars
            fix = np.linalg.lstsq(poly(*X[keep].T), np.nan_to_num(L0 - M), rcond=None)[0]
            R = L[a][r][:, use] - (poly(*X[r].T) @ fix).astype("f4")
            out["left_light"] = R - nmed(R)[:, None]
        M = pixel_phase(M, med, s, mag[keep], X[keep], maps[use], fit=own)
        out[name] = (M - nmed(M)[:, None]).astype("f4")
    return out
