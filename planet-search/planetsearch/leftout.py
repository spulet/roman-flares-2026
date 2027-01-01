"""Stars that were not searched, or were measured badly: how many, why, and which are worth measuring again.

The images are not kept, so without this list a poorly measured star would simply vanish. Every star gets one
reason. Stars that look as if they may dip, despite the poor measurement, go on a short list. That hint is weak
on purpose: it only says where to look again in the public images."""
import numpy as np
import pandas as pd

from .clean import nmed

FALSE, EDGE, BESIDE, GAPS, BRIGHT = "not a star, part of an overexposed one", "at the detector's edge", "beside an overexposed star", "missing from too many images", "too bright, overexposed"
FAINT, NOISY, ASIDE = "too faint to measure well", "noisier than stars of the same brightness", "changes all the time"
FEWER = [BESIDE, NOISY, GAPS]           # the reasons a careful second measurement could fix
HINT, SHORT = 6., 20                    # strength needed for the short list, and its length per section


def dropped(X, ra, dec, mag, core, seen):
    """Stars taken out before the histories are cleaned, one reason each."""
    n = len(X)
    why = np.full(n, "", object)
    from .archive import SIZE as N
    for w, m in ((GAPS, ~seen | ~np.isfinite(mag)), (EDGE, (X.min(1) <= 30) | (X.max(1) >= N - 30)), (FALSE, core)):
        why[m] = w
    k = np.where(why != "")[0]
    return pd.DataFrame(dict(row=k, x=X[k, 0], y=X[k, 1], ra=ra[k], dec=dec[k], mag=mag[k], why=why[k]))


def poor(mag, noise, searched, aside, gaps, faintest, beside=None):
    """Reasons for stars that were cleaned but not searched."""
    e = np.arange(14, 24.1, .25)
    b = np.digitize(mag, e)
    typical = pd.Series(noise).groupby(b).transform("median").values
    why = np.full(len(mag), "", object)
    for w, m in ((FAINT, np.ones(len(mag), bool)), (NOISY, noise > 1.5 * typical), (BESIDE, np.zeros(len(mag), bool) if beside is None else beside), (GAPS, gaps), (FAINT, mag >= faintest), (BRIGHT, mag <= 16.3), (ASIDE, aside)):
        why[m & ~searched] = w
    return why


def finish(section, parts, hint_dip, hint_bump, info, curve):
    """parts: table of all left-out stars (ra, dec, mag, why, id). hints: strength and depth per row, for a dip and for a bump."""
    t = parts.reset_index(drop=True)
    info["not_searched"] = {str(k): int(v) for k, v in t.why.value_counts().items()}
    ok = t.why.isin(FEWER) & t.mag.between(16.8, 20.5)
    t["dip_hint"], t["hint_depth_pct"] = np.round(hint_dip[0], 1), np.round((1 - 10**(-.4 * np.abs(hint_dip[1]))) * 100, 2)
    planet = lambda h: ok & (h[0] >= HINT) & (np.abs(h[1]) > .003) & (np.abs(h[1]) < .1)      # deeper ones are pairs of stars or spilled light
    good = planet(hint_dip)
    info["second_look"] = int(good.sum())
    info["second_look_bumps"] = int(planet(hint_bump).sum())
    short = t[good].sort_values("dip_hint", ascending=False).head(SHORT).copy()
    short["curve"] = [curve(i) for i in short.index]
    short.insert(0, "section", section.name)
    keep = ["section", "ra", "dec", "mag", "why", "dip_hint", "hint_depth_pct", "curve"]
    short[keep].round(6).to_csv(section.path("second_look.csv"), index=False)
    t[ok].drop(columns=["row"], errors="ignore").round(6).to_csv(section.path("measured_badly.csv"), index=False)
    return info


def middle(M):
    return M - nmed(M)[:, None]
