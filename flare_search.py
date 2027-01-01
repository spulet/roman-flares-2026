"""Search the saved brightness records of the 21-hour watch (program 1018, every image) for flares. December 31, 2026.
A flare rises within an image or two and fades slowly. The same search is run three ways: as is, backward in time, and upside down.
Real flares appear only in the first; the other two show how many finds are false. Reads copies; the planet search's files are not changed.
usage: flare_search.py SECTION [SECTION ...]"""
import os, sys, shutil, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
H_ = (__import__('os').environ.get('ROMAN_HOME', '.').rstrip('/') + '/')
SRC, OUT = H_ + 'results/long-watch-rerun/after/', H_ + 'results/flares-long-watch/sections/'
sys.path.insert(0, H_ + 'planet-search')
from planetsearch import season as S
from planetsearch.measure import Section
TAUS = (3., 8., 20., 45., 90.)          # fading times searched, minutes
FAINTEST, NOISIEST = 23., .15
KEEP = 6.                               # events at least this strong are written down; the pass mark is applied later
SLICE = 6000


def prepare(name):
    d = OUT + name
    os.makedirs(d + '/light', exist_ok=True); os.makedirs(d + '/tmp', exist_ok=True)
    for f in os.listdir(SRC + name + '/light'):
        if not os.path.exists(f'{d}/light/{f}'):
            os.link(f'{SRC}{name}/light/{f}', f'{d}/light/{f}')
    for f in ('section.json', 'stars.npz', 'known_gaia.csv', 'known_vsx.csv'):
        if os.path.exists(f'{SRC}{name}/{f}') and not os.path.exists(f'{d}/{f}'):
            shutil.copy(f'{SRC}{name}/{f}', f'{d}/{f}')
    return Section(d)


def filters(t, tau):
    """For a flare starting at each image: the weights that measure its height, against a level and a slope fitted around it."""
    n, pre, post = len(t), max(20., tau), 3 * tau + 20
    W, V, Q, R, ok = np.zeros((n, n)), np.full(n, np.nan), np.zeros((3, n, n)), np.zeros((n, n)), np.zeros(n, bool)
    for k in range(n):
        x = t - t[k]
        j = np.where((x >= -pre) & (x <= post))[0]
        if (x[j] < 0).sum() < 6 or (x[j] >= 0).sum() < 8 or np.diff(t[j]).max() > 15 or x[j[-1]] < 2 * tau + 10:
            continue
        f = np.where(x[j] >= 0, np.exp(-(np.maximum(x[j], 0) + 1) / tau), 0)
        X = np.c_[np.ones(len(j)), x[j] / post, f]
        C = np.linalg.inv(X.T @ X)
        W[k, j], V[k], ok[k], R[k, j] = (C @ X.T)[2], C[2, 2], True, 1
        Q[:, k, j] = np.linalg.qr(X)[0].T
    return dict(tau=tau, W=W.astype('f4'), V=V, Q=Q.astype('f4'), R=R.astype('f4'), dof=R.sum(1) - 3, ok=ok)


def strengths(B, noise, F):
    """B: brightening, stars by images, no gaps. Height and strength for every star and starting image."""
    h = B @ F['W'].T
    rss = np.maximum((B * B) @ F['R'].T - sum((B @ q.T)**2 for q in F['Q']), 0)
    chi = np.sqrt(rss / np.maximum(F['dof'], 1)) / noise[:, None]            # a bad fit counts against the find
    h[:, ~F['ok']] = np.nan
    s = h / (noise[:, None] * np.sqrt(F['V']))
    own = 1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s, 1)[:, None]), 1)   # the star's own ups and downs count as noise
    return h, s / np.maximum(own, 1)[:, None] / np.maximum(chi, 1), chi


def best(B, noise, Fs):
    n = len(B); r = np.arange(n)
    o = {k: np.zeros(n) for k in ('strength', 'k', 'f', 'height', 'chi')}
    for i, F in enumerate(Fs):
        h, s, c = strengths(B, noise, F)
        s = np.nan_to_num(s, nan=-9)
        k = s.argmax(1); u = s[r, k] > o['strength']
        for a, v in (('strength', s[r, k]), ('k', k), ('f', np.full(n, i)), ('height', h[r, k]), ('chi', c[r, k])):
            o[a][u] = v[u]
    return o


def fill(M):
    """Missing points take the middle value of their neighbors in time (nearest five on each side)."""
    B = np.array(M, 'f4'); n = M.shape[1]
    i, j = np.where(~np.isfinite(B))
    for a in range(0, len(i), 200000):
        p, q = i[a:a + 200000], j[a:a + 200000]
        B[p, q] = np.nan_to_num(np.nanmedian(M[p[:, None], np.clip(q[:, None] + np.arange(-5, 6), 0, n - 1)], 1))
    return B


def lone(M, noise):
    """Points far off in one image only, with neighbors on both sides back near normal: cosmic rays and bad pixels. A flare fading in 3 minutes
    still keeps half its height in the next image. Same rule for bright and faint points, and forward and backward."""
    n = M.shape[1]; J = np.clip(np.arange(n)[:, None] + np.arange(-5, 6), 0, n - 1); L = np.empty(M.shape, 'f4')
    for a in range(0, n, 100):
        L[:, a:a + 100] = np.nanmedian(M[:, J[a:a + 100]], 2)
    D = np.nan_to_num(M - L); s = np.sign(D); a = np.abs(D)
    l, r = np.c_[np.zeros(len(D)), D[:, :-1]] * s, np.c_[D[:, 1:], np.zeros(len(D))] * s
    out = (a > 3.5 * noise[:, None]) & (np.maximum(l, r) < .3 * a)
    return np.where(out, np.nan, M), out


def events(M, M0, t, Ff, Fb):
    """Three searches of the same records. M, M0: larger = fainter, in the usual and the smaller circle. t in minutes."""
    noise = S._noise(M, t / 60)
    M, gone = lone(M, noise)
    M0 = np.where(gone, np.nan, M0)
    B, B0 = -fill(M), -fill(M0)
    seen = np.isfinite(M)
    out = []
    for way in ('forward', 'backward', 'upside down'):
        x, x0, sn, F, G = (B, B0, seen, Ff, Fb) if way == 'forward' else (B[:, ::-1], B0[:, ::-1], seen[:, ::-1], Fb, Ff) if way == 'backward' else (-B, -B0, seen, Ff, Fb)
        x, x0, n = np.ascontiguousarray(x), np.ascontiguousarray(x0), x.shape[1]
        e = best(x, noise, F)
        q = np.where(e['strength'] > KEEP)[0]
        if not len(q):
            continue
        other = [np.nan_to_num(strengths(np.ascontiguousarray(x[q][:, ::-1]), noise[q], g)[1], nan=-9)[:, ::-1] for g in G]  # slow rise, fast fall
        for a, i in enumerate(q):
            k, f = int(e['k'][i]), F[int(e['f'][i])]
            tt = t if way != 'backward' else t[-1] - t[::-1]
            y = x[i]
            pre = y[(tt < tt[k]) & (tt > tt[k] - max(20, f['tau']))]
            base = np.median(pre); up = (y - base) > 2.5 * noise[i]
            run = 0
            while k + run < n and up[k + run]:
                run += 1
            w = f['W'][k]; one = int(np.argmax(w * y * (np.arange(n) >= k)))     # the single image that helps most
            y2 = y.copy(); nb = [j for j in (one - 1, one + 1) if 0 <= j < n and j != one]
            y2[one] = min(y[one], np.median(y[max(one - 2, 0):one + 3]))
            near = np.abs(tt - tt[k]) < max(20, f['tau'])
            back = max(float(o[a][near].max()) for o in other)
            sel = f['R'][k] > 0
            out.append(dict(row=int(i), way=way, strength=e['strength'][i], minute=float(tt[k]), at=int(k), fade_minutes=f['tau'], height_mag=e['height'][i], chi=e['chi'][i],
                            images_up=run, small_circle_ratio=float(w @ x0[i]) / e['height'][i], without_best=float(w @ y2) / e['height'][i], other_direction=back, before=float(base / noise[i]),
                            missing=float(1 - sn[i][sel].mean()), noise=float(noise[i])))
    return out, noise


HEIGHTS, FADES = (.02, .04, .08, .15, .3, .8), (4., 12., 40.)


def section(name, say=print):
    t0 = time.time()
    sec = prepare(name)
    H = S.Histories(sec, say)
    t = H.hours * 60
    Ff = [filters(t, a) for a in TAUS]; tb = t[-1] - t[::-1]
    Fb = [filters(tb, a) for a in TAUS]
    stars = np.where((H.mag > 16.3) & (H.mag < FAINTEST))[0]
    E, info = [], []
    for a in range(0, len(stars), SLICE):
        i = stars[a:a + SLICE]
        M, M0 = H.block(i), H.block(i, a=0)
        n = S._noise(M, H.hours); un = S.changing(M, n, H.hours); cov = np.isfinite(M).mean(1)
        j = np.where((n < NOISIEST) & (cov > .7))[0]
        info.append(pd.DataFrame(dict(star=i, noise=n, changing=un, searched=np.isin(np.arange(len(i)), j))))
        ev, _ = events(M[j], M0[j], t, Ff, Fb)
        for e in ev:
            e['star'] = int(i[j[e.pop('row')]]); E.append(e)
    I = pd.concat(info, ignore_index=True); E = pd.DataFrame(E)
    if len(E):
        E['changing'] = E.star.isin(I.star[I.changing]); E['beside'] = H.beside[E.star]
        E['mag'], E['ra'], E['dec'], E['x'], E['y'], E['sat'] = H.mag[E.star], H.ra[E.star], H.dec[E.star], *H.X[E.star].T, H.sat[E.star]
        E.insert(0, 'section', name)
    # made-up flares, added to the raw records of real stars before any cleaning
    rng = np.random.default_rng(int(name[-2:])); P = []
    ok = I[I.searched & ~I.changing].star.values
    pick = np.sort(rng.choice(ok, min(9000, len(ok)), False))
    A, tau = rng.choice(HEIGHTS, len(pick)), rng.choice(FADES, len(pick)); on = rng.uniform(20, t[-1] - 20, len(pick))
    x = t[None] - on[:, None]
    add = (-2.5 * np.log10(1 + A[:, None] * np.where(x >= 0, np.exp(-np.maximum(x, 0) / tau[:, None]), 0))).astype('f4')
    for a in range(0, len(pick), SLICE):
        q = slice(a, a + SLICE)
        ev, _ = events(H.block(pick[q], add=add[q]), H.block(pick[q], a=0, add=add[q]), t, Ff, Fb)
        for e in ev:
            if e['way'] == 'forward':
                e['plant'] = a + e.pop('row'); P.append(e)
    T = pd.DataFrame(dict(star=pick, mag=H.mag[pick], planted_height=A, planted_fade=tau, planted_minute=on))
    P = T.join(pd.DataFrame(P).set_index('plant'), how='left') if P else T
    d = OUT + name + '/'
    E.to_csv(d + 'events.csv', index=False); P.to_csv(d + 'planted.csv', index=False); I.to_csv(d + 'stars_searched.csv', index=False)
    np.savez(d + 'place.npz', X=H.X, mag=H.mag, maps=H.maps, hours=H.hours, exposure=H.frames.exposure.values.astype(str), time=H.frames.time.values.astype(str))
    del H
    import gc; gc.collect()
    for f in os.listdir(d + 'tmp'):
        try: os.remove(d + 'tmp/' + f)
        except OSError: pass
    json.dump(dict(stars=len(I), searched=int(I.searched.sum()), images=len(t), hours=float(t[-1] / 60), minutes=round((time.time() - t0) / 60, 1)), open(d + 'done.json', 'w'))
    say(name, 'searched', int(I.searched.sum()), 'events', E.way.value_counts().to_dict() if len(E) else 0, round((time.time() - t0) / 60, 1), 'min', flush=True)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        if not os.path.exists(OUT + n + '/done.json'):
            section(n)
