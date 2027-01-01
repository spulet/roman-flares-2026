"""Ranks what the full searches found, follows each star from week to week, and measures how well the search is doing.

Levels: 1 strong planet candidate, 2 promising, 3 watch, 4 probably not a planet, 5 already known.
The rules are in `level` and nowhere else. Change them there, and add a line to RULES with the date."""
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .catalogs import flat
from .files import whole

LEVELS = {1: "Strong planet candidates", 2: "Promising", 3: "Watch", 4: "Probably not a planet", 5: "Already known"}
RULES = [("2026-12-30", "First version of the ranking.")]
SAME = .3               # arcseconds: closer than this in two weeks is the same star
PAIR = ("every other dip has a different depth", "a second dip halfway")            # cautions that point to two stars
DOUBT = {"other stars dipped at the same time": "other stars dipped at the same moment, so it may be the camera", "a star that changes sits": "a changing star next to it may be the cause", "a smooth wave fits too": "may be a star that changes all the time"}


def _same_cycle(a, b):
    """The same cycle, or one of them is half or twice the other."""
    if not (np.isfinite(a) and np.isfinite(b)) or min(a, b) <= 0:
        return False
    return min(abs(a / b / q - 1) for q in (1, .5, 2)) < .01


def level(r, before=None):
    """(level, reason) of one row of everything_tested.csv, or None if it failed the checks.
    before: this star's row in an earlier weekly report that came from an earlier search, or None."""
    v, note = str(r.verdict)[0], str(r.caution) if isinstance(r.caution, str) else ""
    if v == "4" or (isinstance(r.known_as, str) and r.known_as.strip()):
        return 5, "on a list of known changing stars"
    if v not in "123":
        return None
    size = str(r.size_note)
    planet, big = size == "planet size possible", size == "too big for a planet"
    repeats, times = np.isfinite(r.cycle_days), int(r.times_seen) if np.isfinite(r.times_seen) else 1
    if big:
        return 4, "too big for a planet"
    for p in PAIR:
        if p in note:
            return 4, "looks like a pair of stars: " + p
    if not planet and size != "on the edge" and r.depth_pct > 4:
        return 4, "deep and of unknown size, so probably a pair of stars"
    for d, why in DOUBT.items():
        if d in note:
            return 3, why
    if "smooth wave" in str(r.verdict):
        return 3, "may be a star that changes all the time"
    if repeats and v == "1":
        if times >= 3 and planet:
            if str(r.catalogs) != "checked":
                return 2, "three or more dips, but the lists of known stars could not be checked"
            if before is None:
                return 2, "three or more dips; needs a second weekly search to confirm it"
            if not _same_cycle(r.cycle_days, before.cycle_days):
                return 2, "three or more dips, but last week's search gave another cycle"
            return 1, f"{times} matching dips, planet size possible, confirmed by a second weekly search"
        return 2, f"{times} matching dips" + ("" if planet else ", size on the edge" if size == "on the edge" else ", size unknown")
    if v == "2" and planet and r.whole_dip_seen == "yes":
        return 2, "one clear dip, planet size possible"
    return 3, "one dip" + (", only partly seen" if r.whole_dip_seen != "yes" else "" if planet else ", size not known to fit a planet")


def _match(t, old):
    """For every row of t, the row number in old of the same star, or -1."""
    if not len(t) or not len(old):
        return np.full(len(t), -1)
    ra0, dec0 = t.ra.median(), t.dec.median()
    d, i = cKDTree(flat(old.ra, old.dec, ra0, dec0)).query(flat(t.ra, t.dec, ra0, dec0), distance_upper_bound=SAME)
    return np.where(np.isfinite(d), i, -1)


def _once(t):
    """One row per star: sections of neighboring fields can overlap."""
    if len(t) < 2:
        return t
    t = t.sort_values(["level", "strength"], ascending=[True, False])
    pairs = cKDTree(flat(t.ra, t.dec, t.ra.median(), t.dec.median())).query_pairs(.2)
    return t.drop(index=t.index[sorted({max(p) for p in pairs})])


def rank(C, book, day, searched):
    """Rank every tested dip and compare with earlier weeks.

    C: all tested dips. book: the ledger of earlier weeks (one row per star and week). searched: section -> when it was last fully searched.
    Returns (this week's ranked dips, counts of upside-down dips per level, stars that disappeared, the new ledger)."""
    book = book[book.week < day] if len(book) else book                         # writing the same week twice replaces it
    last = book.sort_values("week").groupby("id").tail(1).reset_index(drop=True) if len(book) else book
    D, U = C[C.kind == "dip"], C[C.kind != "dip"]
    up = {k: 0 for k in LEVELS}
    for r in U.itertuples():
        x = level(r)
        if x:
            up[x[0]] += 1
    j = _match(D, last)
    rows = []
    for n, (i, r) in enumerate(D.iterrows()):
        old = last.iloc[j[n]] if j[n] >= 0 else None
        fresh = old is not None and str(old.searched) < str(searched.get(r.section, ""))       # the same search twice confirms nothing
        kept = old is not None and old.level == 1 and str(old.searched) == str(searched.get(r.section, ""))
        x = level(r, old if fresh else None)
        if not x:
            continue
        if kept and x[0] == 2:
            x = (1, old.reason)
        move = "new" if old is None else "up" if x[0] < old.level else "down" if x[0] > old.level else "same"
        rows.append({**r.to_dict(), "level": x[0], "reason": x[1], "move": move, "last_level": np.nan if old is None else old.level, "id": "" if old is None else old.id,
                     "first_week": day if old is None else old.first_week, "searched": searched.get(r.section, "")})
    T = _once(pd.DataFrame(rows, columns=[*D.columns, "level", "reason", "move", "last_level", "id", "first_week", "searched"]))
    T = T.sort_values(["level", "strength"], ascending=[True, False]).reset_index(drop=True)
    n = max([int(x[1:]) for x in book.id], default=0) if len(book) else 0
    for i in T.index[T.id == ""]:
        n += 1
        T.loc[i, "id"] = f"R{n:05d}"
    gone = last[~last.id.isin(T.id) & (last.level <= 3)] if len(last) else last
    if len(gone):           # only if its section was searched again since
        gone = gone[(gone.week == last.week.max()) & np.array([str(s) < str(searched.get(c, "")) for s, c in zip(gone.searched, gone.section)], bool)]
    keep = ["id", "week", "level", "reason", "ra", "dec", "mag", "depth_pct", "cycle_days", "times_seen", "strength", "section", "searched", "first_week"]
    new = T.assign(week=day)[keep]
    return T, up, gone, pd.concat([x for x in (book, new) if len(x)], ignore_index=True) if len(book) or len(new) else new


def known_stars(folder, sections):
    """Of the known eclipsing stars that could have been caught, how many did the search report? (known, reported)"""
    known = found = 0
    for s in sections:
        d = os.path.join(folder, s)
        f = [os.path.join(d, x) for x in ("known_vsx.csv", "searched.npz", "changing_stars.csv", "found.pkl")]
        if not all(os.path.exists(x) for x in f):
            continue
        k = pd.read_csv(f[0])
        period = pd.to_numeric(k.Period, errors="coerce")
        k = k[k.Type.astype(str).str.strip().str.startswith("E") & (period > .1) & (period < 7)]
        z = np.load(f[1])
        if not len(k) or not len(z["ra"]):
            continue
        ra0, dec0 = np.median(z["ra"]), np.median(z["dec"])
        dist, i = cKDTree(flat(z["ra"], z["dec"], ra0, dec0)).query(flat(pd.to_numeric(k[k.columns[0]], errors="coerce").fillna(0), pd.to_numeric(k[k.columns[1]], errors="coerce").fillna(0), ra0, dec0))
        i = np.unique(i[dist < .8])
        i = i[(z["mag"][i] > 16.5) & (z["mag"][i] < 20)]
        got = set(pd.read_csv(f[2]).star) | set(pd.read_pickle(f[3]).star)
        known, found = known + len(i), found + sum(int(x) in got for x in i)
    return known, found


def planted(folder, sections):
    """Share of planted dips found, by depth, over the sections tested this week."""
    R = [pd.read_csv(f) for f in (os.path.join(folder, s, "recovery.csv") for s in sections) if os.path.exists(f)]
    out = {}
    if R:
        q = pd.concat(R)
        for (a, b), g in q[q.planted > 0].groupby(["depth_from_pct", "depth_to_pct"]):
            out[f"{a:g} to {b:g}%"] = round(float((g.found_pct * g.planted).sum() / g.planted.sum()), 1)
    return out


def keep_table(t, path):
    with whole(path) as part:
        t.to_csv(part, index=False)


def read_table(path, columns=()):
    try:
        return pd.read_csv(path, dtype={"week": str, "searched": str, "first_week": str, "id": str}, keep_default_na=True).fillna({"searched": "", "reason": ""})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=list(columns))
