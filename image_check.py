"""Go back to the images for every find: is the extra light there, and does it come from the star? Uses the planet search's own picture check,
then draws small pictures of the star before, during and after. usage: image_check.py OUTFOLDER SECTION [...]"""
import sys, os, warnings; warnings.filterwarnings('ignore')
H = (__import__('os').environ.get('ROMAN_HOME', '.').rstrip('/') + '/'); sys.path[:0] = [H + 'planet-search', H + 'results/flares-long-watch/code']
import numpy as np, pandas as pd
from planetsearch import pictures, archive
from planetsearch.measure import Section, poly
from rules import good
D0 = H + 'results/flares-long-watch/sections/'


def plan_for(e, hours):
    n = len(hours)
    def plan(r):
        g = e.loc[r.Index]; back = g.way == 'backward'
        k = n - 1 - int(g['at']) if back else int(g['at'])
        m = int(min(g.images_up, 8)); step = -1 if back else 1
        i = np.arange(k, k + step * m, step); i = np.sort(i[(i >= 0) & (i < n)])
        quiet = max(int(4 * g.fade_minutes / 2), m + 4)
        o = np.r_[np.arange(k - step * 2, k - step * 10, -step), np.arange(k + step * quiet, k + step * (quiet + 6), step)]
        o = np.sort(o[(o >= 0) & (o < n)])
        return [(i, o)], [o]
    return plan


def main(out, names):
    os.makedirs(out + '/pictures', exist_ok=True)
    for name in names:
        s = Section(D0 + name); e = pd.read_csv(D0 + name + '/events.csv')
        e = e[good(e) & (e.way != 'upside down')].reset_index(drop=True)
        if not len(e):
            pd.DataFrame().to_csv(f'{out}/{name}.csv'); print(name, 'none', flush=True); continue
        z = np.load(D0 + name + '/place.npz', allow_pickle=True)
        D = dict(X=z['X'], mag=z['mag'], maps=z['maps'], frames=pd.DataFrame(dict(exposure=z['exposure'].astype(str))))
        rise = 10**(.4 * e.height_mag) - 1
        e['rise_pct'] = 100 * rise
        c = pd.DataFrame(dict(star=e.star, d=2.5 * np.log10(1 - np.minimum(rise, .95))), index=e.index)
        plan = plan_for(e, z['hours'])
        r = pictures.check(s, D, c, plan, say=lambda *a: None, threads=24)
        e = pd.concat([e, r.drop(columns=['star', 'passed']).add_prefix('img_')], axis=1)
        e['utc'] = [str(z['time'][len(z['time']) - 1 - a if w == 'backward' else a])[:19] for a, w in zip(e['at'], e.way)]
        for q in e.itertuples():
            try: draw(s, D, q, plan, out)
            except Exception as x: print('no picture', name, q.star, repr(x)[:120])
        e.to_csv(f'{out}/{name}.csv', index=False)
        print(name, len(e), flush=True)


def cut(s, D, star, k, half=8):
    key = s.keys(D['frames'].exposure[k])[0]
    px, py = (poly(*D['X'][[star]].T) @ D['maps'][k])[0]; x, y = int(round(px)), int(round(py))
    d, sat, bad = archive.read_strip(key, y - half, y + half + 1, archive.strip_index(key))
    return d[:, x - half:x + half + 1].astype(float), bad[:, x - half:x + half + 1], (px - x + half, py - y + half)


def draw(s, D, q, plan, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    (inn, o), = plan(q)[0]
    phase = lambda k: (poly(*D['X'][[q.star]].T) @ D['maps'][k])[0]
    n = len(D['maps']); inn = inn[:4]
    fig, ax = plt.subplots(3, len(inn), figsize=(2.3 * len(inn), 7), squeeze=False)
    free = np.setdiff1d(np.arange(n), np.arange(min(inn.min(), o.min()) , max(inn.max(), o.max()) + 1))
    P = np.array([phase(k) for k in range(n)])
    for a, k in enumerate(inn):
        d, bad, c = cut(s, D, q.star, k)
        near = np.hypot(*((P - P[k] + .5) % 1 - .5).T); near[np.setdiff1d(np.arange(n), free)] = 9   # quiet images with the star at the same place within a pixel
        R = []
        for j in np.argsort(near)[:6]:
            try: R.append(cut(s, D, q.star, j)[0])
            except Exception: pass
        R = np.median(R, 0); lo, hi = np.percentile(R, [5, 99.5])
        for b, (im, v) in enumerate(((R, (lo, hi)), (d, (lo, hi)), (d - R, (-.5 * (hi - lo), .5 * (hi - lo))))):
            ax[b, a].imshow(im, origin='lower', cmap='gray', vmin=v[0], vmax=v[1]); ax[b, a].plot(*c, 'r+', ms=16, mew=.6); ax[b, a].set_xticks([]); ax[b, a].set_yticks([])
            yy, xx = np.where(bad); ax[b, a].plot(xx, yy, 'cx', ms=3) if b else None
        ax[0, a].set_title(['quiet', '', '', ''][a] or '', fontsize=8); ax[1, a].set_title(f'image {k}', fontsize=8)
    fig.suptitle(f'{q.section} star {q.star} {q.way} +{q.rise_pct:.0f}%\nrows: quiet, during, difference', fontsize=8); fig.tight_layout(); fig.savefig(f'{out}/pictures/{q.section}_{q.star}_{q.way}.png', dpi=75); plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
