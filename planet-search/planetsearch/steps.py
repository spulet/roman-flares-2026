"""The steps behind each command, for one section at a time."""
import json
import os

import numpy as np
import pandas as pd

from . import catalogs, colors, leftout, pictures, season, visits
from .clean import clean

COLUMNS = ["name", "verdict", "caution", "ra", "dec", "mag", "depth_pct", "strength", "found_by", "middle_utc", "length_hours", "cycle_days", "times_seen",
           "whole_dip_seen", "known_as", "catalogs", "depth_in_images_pct", "strength_in_images", "light_shift", "neighbor_excluded_beyond_mas", "why",
           *colors.COLUMNS, "kind", "section", "star", "curve"]


def _pct(d):
    return (1 - 10**(-.4 * np.abs(d))) * 100


def _utc(frames, h):
    t0 = pd.to_datetime(frames.time.iloc[0])
    return [(t0 + pd.Timedelta(hours=float(x))).strftime("%Y-%m-%d %H:%M") for x in h]


def _curve(y, bins=None):
    f = (10**(-.4 * np.asarray(y, float)) - 1) * 1000
    return "|".join("" if not np.isfinite(v) else str(int(round(v))) for v in f)


def _load(section, say):
    """Decide from the image times which of the two searches fits."""
    fr = section.frames()
    lay = visits.Layout(np.sort(fr.hours.values.astype(float)))
    return "season" if lay.season else "visits"


def prepared(section):
    """Leave a mark: the part of a search that needs the most memory is over, so another search may start."""
    open(section.path("tmp", "prepared"), "w").close()


def search(section, say=print, controls=True, test=False, faintest=21., single=None, repeat=None):
    """Find dips. Bumps (upside-down dips) go through every step too, because their number shows how many dips are false."""
    mode = _load(section, say)
    info = dict(mode=mode, section=section.name)
    if mode == "visits":
        if single is not None or repeat is not None:
            say("  --single and --repeat only apply to long watches; these images use the September rules")
        D = clean(section, say)
        prepared(section)
        lay = visits.Layout(D["frames"].hours.values, D["maps"])
        C = visits.changing_stars(D, lay)
        aside = (C.changing & ~C.small_dip).values.copy()      # searched too, but only small dips are kept, with a note
        S = visits.Searcher(D, lay)
        r = visits.merge_rules(S.search())
        r = r[~aside[r.star.values.astype(int)] | (np.abs(r.d.values.astype(float)) < .1)].reset_index(drop=True)     # deep ones stay in the changing-star table
        aside = C.changing.values.copy()                       # a small dip that neither rule took is still a changing star, not a quiet one
        aside[r.star.values.astype(int)] = False
        h = lay.hours
        first, last = np.array([h[lay.visit == v][0] for v in range(lay.n)]), np.array([h[lay.visit == v][-1] for v in range(lay.n)])
        if len(r):
            a, z = r.a.values.astype(int), (r.a + r.L - 1).values.astype(int)
            r["middle"], r["length"] = (first[a] + last[z]) / 2, last[z] - first[a]
            r["whole"] = np.where((a > 0) & (z < lay.n - 1), "yes", "no")
            r["strength"], r["events"], r["cycle"] = np.abs(r.s), r.L, np.nan
            r["found_by"] = "rule " + r.rules.str.replace("+", " and ")
            r["curve"] = [_curve(D["big"][k]) for k in r.star]
            r["same_time"], r["wave"], r["beside"] = 0, C.changing.values[r.star], D["beside"][r.star.values.astype(int)]
        done = np.zeros(len(D["mag"]), bool)
        done[S.ok] = True
        done &= ~aside
        why = leftout.poor(D["mag"], S.nb, done, aside, ~np.isfinite(S.b).all(1), 99, D["beside"])
        k = np.where(why != "")[0]
        left = pd.concat([pd.DataFrame(dict(ra=D["ra"][k], dec=D["dec"][k], mag=D["mag"][k], why=why[k])), D["left"]], ignore_index=True)
        big = np.concatenate([D["big"][k], D["left_light"]])
        up, down = visits.hint(big, lay)
        info = leftout.finish(section, left, up, down, info, lambda i: _curve(big[i]))
        info.update(searched=int(done.sum()), hours=float(h[-1]), rule2=lay.n == 10)
        if test:
            visits.recovery(S).to_csv(section.path("recovery.csv"), index=False)
        store = dict(X=D["X"], ra=D["ra"], dec=D["dec"], mag=D["mag"], maps=D["maps"])
        frames = D["frames"]
        i = np.where(aside)[0]
        ch = C.iloc[i].assign(star=i, curve=[_curve(D["big"][k]) for k in i], depth=_pct(np.ptp(np.nan_to_num(S.b[i]), 1)))
    else:
        single, repeat = season.pass_marks(single, repeat)
        info["pass_marks"] = dict(single=single, repeat=repeat)
        say(f"  pass marks: {single:g} for single dips, {repeat:g} for repeating ones")
        H = season.Histories(section, say)
        prepared(section)
        frames, h = H.frames, H.hours
        rows = []
        for flip in ((False, True) if controls else (False,)):
            A, B, q = season.run(H, flip=flip, faintest=faintest, single=single, repeat=repeat)
            for t, n in ((B, "repeats"), (A, "single dip")):
                t = season.mark_shared(t, hours=h).assign(found_by=n)
                t["d"] = t.d * (-1 if flip else 1)
                rows.append(t)
            if not flip:
                info.update(searched=q["searched"])
                t = q["state"]
                done, aside, gaps = (np.zeros(len(H.mag), bool) for _ in range(3))
                noise = np.full(len(H.mag), np.nan)
                done[t.star], aside[t.star], gaps[t.star], noise[t.star] = t.searched, t.aside, t.gaps, t.noise
                why = leftout.poor(H.mag, noise, done, aside, gaps, faintest, H.beside)
                fix = np.isin(why, leftout.FEWER)
                k, u = np.where(fix)[0], np.where((why != "") & ~fix)[0]
                T = lambda i: pd.DataFrame(dict(ra=H.ra[i], dec=H.dec[i], mag=H.mag[i], why=why[i]))
                left = pd.concat([T(k), T(u), H.left], ignore_index=True)
                pad = np.zeros(len(u) + len(H.left))
                a = season.hint(H, k)
                up, down = (tuple(np.concatenate([a[s][j], pad]) for j in (0, 1)) for s in (0, 1))
                info = leftout.finish(section, left, up, down, info, lambda i: "")
                un = q["unsteady"]
            say(f"  {'bumps (false-alarm check)' if flip else 'dips'}: {len(B)} repeating, {len(A)} single")
        r = pd.concat([x for x in rows if len(x)], ignore_index=True) if any(len(x) for x in rows) else pd.DataFrame(columns=["star", "d"])
        if len(r):
            edge = .65 * r.length
            r["whole"] = np.where((r.middle - edge > 0) & (r.middle + edge < h[-1]), "yes", "no")
            nb = max(1, len(h) // 400)
            cur = {k: H.block(np.array([k]))[0] for k in r.star.unique()}
            r["curve"] = [_curve(np.nanmean(np.r_[cur[k], np.full(-len(h) % nb, np.nan)].reshape(-1, nb), 1)) for k in r.star]
            r["beside"] = H.beside[r.star.values.astype(int)]
            r["flickers"] = [season.flickers(cur[x.star], h, x) for x in r.itertuples()]
            r["shape"] = [season.shape(np.sign(x.d) * cur[x.star], h, x.middle, x.length, x.cycle) if np.isfinite(x.cycle) else np.nan for x in r.itertuples()]
            info["curve_step"] = nb
        info.update(hours=float(h[-1]))
        if test:
            season.recovery(H, single=single, repeat=repeat).to_csv(section.path("recovery.csv"), index=False)
        del H.T
        for n in ("table.json", "table0.npy", "table1.npy"):      # large working copies, quick to make again
            try:
                os.remove(section.path("tmp", n))
            except PermissionError:       # Windows keeps a file that is still open; the next search writes over it
                say(f"  left {n} on the disk")
        store = dict(X=H.X, ra=H.ra, dec=H.dec, mag=H.mag, maps=H.maps)
        ch = pd.DataFrame(dict(star=un))
    np.savez(section.path("searched.npz"), **store)
    frames.to_csv(section.path("frames_used.csv"), index=False)
    for t in (r, ch):
        k = t.star.values.astype(int)
        t["ra"], t["dec"], t["mag"] = store["ra"][k], store["dec"][k], store["mag"][k]
    r.to_pickle(section.path("found.pkl"))
    ch.round(5).to_csv(section.path("changing_stars.csv"), index=False)
    info.update(images=len(frames), stars=len(store["mag"]), dips=int((r.d > 0).sum()), bumps=int((r.d < 0).sum()), changing=len(ch))
    json.dump(info, open(section.path("search.json"), "w"), indent=1)
    say(f"  searched {info['searched']:,} of {info['stars']:,} stars: {info['dips']} dips, {info['bumps']} bumps, {len(ch)} changing stars set aside")
    return info


def check(section, say=print, most=300):
    """Look at the images for each dip, look its star up, and give a verdict."""
    r = pd.read_pickle(section.path("found.pkl"))
    info = json.load(open(section.path("search.json")))
    z = np.load(section.path("searched.npz"))
    fr = pd.read_csv(section.path("frames_used.csv"), parse_dates=["time"])
    D = dict({k: z[k] for k in z.files}, frames=fr)
    hours = fr.hours.values.astype(float) - float(fr.hours.values[0])
    known = catalogs.nearby(section, D["ra"], D["dec"], pd.to_datetime(fr.time.iloc[0]).year + .5)
    err = (np.nan, np.nan, 0)
    if not isinstance(known["gaia"], str):
        err = catalogs.position_error(D["ra"], D["dec"], D["mag"], known["gaia"])
    info["position_error_arcsec"] = [round(float(err[0]), 3), round(float(err[1]), 3)]
    if np.isfinite(err[0]):         # tie every position to Gaia
        for t in (r, D):
            t["ra"] = t["ra"] - err[0] / 3600 / np.cos(np.radians(np.median(D["dec"])))
            t["dec"] = t["dec"] - err[1] / 3600
    if np.isfinite(err[0]) and not info.get("lists_tied"):
        for f in ("second_look.csv", "measured_badly.csv"):
            if os.path.exists(section.path(f)):
                t = pd.read_csv(section.path(f))
                t["ra"] = (t.ra - err[0] / 3600 / np.cos(np.radians(np.median(D["dec"])))).round(6)
                t["dec"] = (t.dec - err[1] / 3600).round(6)
                t.to_csv(section.path(f), index=False)
        info["lists_tied"] = True
    r = r.sort_values("strength", ascending=False).reset_index(drop=True) if len(r) else r
    if len(r) > most:
        say(f"  only the strongest {most} of {len(r)} go to the image check")
        r = r.iloc[:most].reset_index(drop=True)
    if len(r):
        if info["mode"] == "visits":
            plan = pictures.visit_plan(visits.Layout(hours, D["maps"]))
        else:
            plan = season.season_plan(type("H", (), dict(hours=hours)))
        K = pictures.check(section, D, r, plan, say)
        r = pd.concat([r, K.drop(columns="star")], axis=1)
        ch = pd.read_csv(section.path("changing_stars.csv"))
        r["changing_near"] = np.inf
        for i in r.index:
            d = np.hypot(*(D["X"][ch.star.values[ch.star.values != r.star[i]].astype(int)] - D["X"][r.star[i]]).T) * pictures.PIXEL_MAS / 1000
            r.loc[i, "changing_near"] = d.min() if len(d) else np.inf
        r = catalogs.label(r, known, float(np.median(D["ra"])), float(np.median(D["dec"])))
        out = _verdicts(r, info, section.name, fr)
        try:
            out = colors.add(section, D, out, say)[COLUMNS]
        except Exception as x:          # sizes are extra: never lose the finds over them
            say(f"  no sizes this time: {x}")
    else:
        out = pd.DataFrame(columns=COLUMNS)
    out.to_csv(section.path("candidates.csv"), index=False)
    ok = out.verdict.str.startswith(("1", "2", "3"))
    info.update(dips_passed=int((ok & (out.kind == "dip")).sum()), bumps_passed=int((ok & (out.kind != "dip")).sum()))
    json.dump(info, open(section.path("search.json"), "w"), indent=1)
    say(f"  {info['dips_passed']} of {info['dips']} dips passed; {info['bumps_passed']} of {info['bumps']} bumps did")
    return out


def _verdicts(r, info, name, fr):
    g = lambda c, v=np.nan: r[c] if c in r else pd.Series(v, index=r.index)
    pct, rep = _pct(r.d), g("cycle").notna()
    limit = 3 * g("offset_error_mas")
    caution = []
    for i in r.index:
        c = []
        if r.whole[i] == "no":
            c.append("only part of the dip was seen")
        if pct[i] > 4:
            c.append("deep, so more likely a pair of stars")
        if rep[i] and g("odd_even")[i] > 3:
            c.append("every other dip has a different depth, as in a pair of stars")
        if rep[i] and g("second_dip")[i] > 4:
            c.append("a second dip halfway through the cycle, as in a pair of stars")
        if rep[i] and r.events[i] == 2:
            c.append("seen only twice")
        if g("same_time", 0)[i] >= 3:
            c.append(f"{int(r.same_time[i])} other stars dipped at the same time, so it may be the camera" + (", though luck explains it too in a watch this short" if g("luck", 0.)[i] >= .05 else ""))
        if g("changing_near")[i] < 1.5:
            c.append(f"a star that changes sits {r.changing_near[i]:.1f} arcseconds away and may be the cause")
        if g("wave", False)[i]:
            c.append("a smooth wave fits too, so it may be a star that changes all the time")
        if g("beside", False)[i]:
            c.append("beside an overexposed star, so the measurement is less certain")
        if limit[i] > 110:
            c.append(f"a neighbor within {limit[i] / 1000:.2f} arcseconds cannot be ruled out")
        caution.append("; ".join(c))
    smooth, unclear = rep & (g("shape") < season.SMOOTH), rep & (g("shape") >= season.SMOOTH) & (g("shape") <= season.SEPARATE)
    camera, flickers = season.from_camera(g("same_time", 0), g("luck", 0.)), g("flickers", False).astype(bool)
    v = np.where(~r.passed.astype(bool), "5 failed the image check", np.where(flickers, "5 flickers between images", np.where(camera, "5 many stars dipped together", np.where(r.known_as != "", "4 known variable star",
        np.where(smooth, "5 smooth wave, not separate dips", np.where(unclear, "3 repeats, but may be a smooth wave", np.where(rep, "1 repeats", np.where(r.why == "passed, light slightly off center", "3 light slightly off center", np.where(r.why == pictures.OVER, "3 star partly overexposed", np.where(r.why == "passed, but only just", "3 just below the usual pass mark", np.where(g("wave", False).astype(bool), "3 one dip or a changing star", np.where((info["mode"] == "visits") & (r.events < 2), "3 seen in one visit", "2 seen once, clearly" if info["mode"] == "season" else "2 seen in several visits"))))))))))))
    out = pd.DataFrame(dict(verdict=v, caution=caution, ra=r.ra.round(6), dec=r.dec.round(6), mag=r.mag.round(2), depth_pct=pct.round(2), strength=r.strength.round(1),
                            found_by=r.found_by, middle_utc=_utc(fr, r.middle.values), length_hours=r.length.round(2), cycle_days=(g("cycle") / 24).round(5), times_seen=r.events,
                            whole_dip_seen=r.whole, known_as=r.known_as, catalogs=r.catalogs, depth_in_images_pct=g("depth_pct").astype(float).round(2),
                            strength_in_images=g("image_strength").astype(float).round(1), light_shift=g("shift_strength").astype(float).round(1),
                            neighbor_excluded_beyond_mas=limit.astype(float).round(0), why=r.why, kind=np.where(r.d > 0, "dip", "bump (false-alarm check)"),
                            section=name, star=r.star, curve=r.curve))
    out = out.sort_values(["kind", "verdict", "strength"], ascending=[False, True, False])
    out = pd.concat([out[out.kind == "dip"], out[out.kind != "dip"]]).reset_index(drop=True)
    out[colors.COLUMNS] = [colors.NOTES[""]] + [np.nan] * 4 + [""]
    out.insert(0, "name", [f"{name}_{'D' if k == 'dip' else 'B'}{i + 1:03d}" for i, k in enumerate(out.kind)])
    return out[COLUMNS]
