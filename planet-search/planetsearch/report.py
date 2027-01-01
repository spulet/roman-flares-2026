"""One web page and one table for everything found, across all sections in an output folder."""
import datetime
import glob
import hashlib
import html
import json
import os
import shutil

import numpy as np
import pandas as pd

VERDICTS = {"1": "Repeats and passed the checks", "2": "Clear single dips that passed the checks", "3": "Weaker finds that passed the checks"}
CSS = """:root{color-scheme:dark;--bg:#0b0c10;--ink:#eff0f3;--mut:#a9afba;--line:#2b2e38;--dot:#c9ced8;--dip:#ff9384}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:40px 16px 80px}h1{font-size:34px;line-height:1.15;margin:0 0 12px}h2{font-size:23px;margin:44px 0 10px}
p{max-width:70ch}.m{color:var(--mut);font-size:14px}.t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;color:var(--mut);font-weight:600}td,th{padding:7px 12px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:26px}.g h3{font-size:16px;margin:0;overflow-wrap:anywhere}.g p{margin:2px 0;font-size:14px;color:var(--mut)}
svg{width:100%;display:block}text{fill:var(--mut);font-size:11px}"""


def _plot(r, hours, step):
    y = np.array([float(v) / 10 if v else np.nan for v in str(r.curve).split("|")])
    x = np.array([np.nanmean(hours[i:i + step]) for i in range(0, len(hours), step)])[:len(y)]
    t = r._mid
    inn = np.abs(((x - t + r.cycle_days * 12) % (r.cycle_days * 24) - r.cycle_days * 12) if np.isfinite(r.cycle_days) else x - t) <= r.length_hours / 2 + .02
    ok = np.isfinite(y)
    lo, hi = min(np.nanpercentile(y, 1), -1) * 1.15, max(np.nanpercentile(y, 99), 1) * 1.15
    X, Y = lambda v: 34 + v / max(hours[-1], .1) * 248, lambda v: 8 + (hi - np.clip(v, lo, hi)) / (hi - lo) * 112
    s = "".join(f'<line x1="34" x2="284" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--line)"/><text x="29" y="{Y(v) + 4:.1f}" text-anchor="end">{f"{v:+.0f}" if v else 0}%</text>'
                for v in sorted({0, round(lo / 1.15), round(hi / 1.15)}) if v == 0 or abs(Y(v) - Y(0)) > 12)
    s += "".join(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{3 if len(y) < 80 else 1.6}" fill="var(--{"dip" if i else "dot"})"/>' for a, b, i in zip(x[ok], y[ok], inn[ok]))
    days = hours[-1] > 72
    for v in np.linspace(0, hours[-1], 5):
        s += f'<text x="{X(v):.0f}" y="138" text-anchor="middle">{v / 24 if days else v:.1f}</text>'
    return f'<svg viewBox="0 0 300 156" role="img" aria-label="Brightness over time">{s}<text x="164" y="153" text-anchor="middle">{"days" if days else "hours"} since the first image</text></svg>'


def _badly(folder, S, e, show=30):
    """Stars that were skipped or measured badly: how many, why, and which to look at again."""
    n = pd.DataFrame([s["not_searched"] for s in S if "not_searched" in s]).sum().sort_values(ascending=False)
    if not len(n):
        return ""
    o = ['<h2>Stars it could not measure well</h2><p>The images are not kept, so this shows what was skipped. A star that matters can still be measured again from the public images.</p>'
         '<div class="t"><table><thead><tr><th>Why it was not searched</th><th>Stars</th></tr></thead><tbody>']
    o += [f"<tr><td>{e(k[:1].upper() + k[1:])}</td><td>{int(v):,}</td></tr>" for k, v in n.items()] + ["</tbody></table></div>"]
    t = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "*", "second_look.csv")))]
    t = pd.concat([x for x in t if len(x)], ignore_index=True) if any(len(x) for x in t) else pd.DataFrame()
    a, b = sum(s.get("second_look", 0) for s in S), sum(s.get("second_look_bumps", 0) for s in S)
    if len(t):
        t = t.sort_values("dip_hint", ascending=False)
        t.to_csv(os.path.join(folder, "second_look.csv"), index=False)
        o.append(f"<h3>Worth measuring again</h3><p>{a:,} of the badly measured stars seem to dim, but {b:,} seem to brighten in the same way, so most of these hints are poor measurements and not real dips. "
                 f"The strongest {min(show, len(t))} are shown. second_look.csv has up to 20 for each section, and measured_badly.csv in each section folder has every one.</p>"
                 '<div class="t"><table><thead><tr><th>Position</th><th>Magnitude</th><th>Possible dip</th><th>Strength</th><th>Problem</th></tr></thead><tbody>')
        o += [f"<tr><td>{r.ra:.5f}, {r.dec:.5f}</td><td>{r.mag:.1f}</td><td>{r.hint_depth_pct:.1f}%</td><td>{r.dip_hint:.0f}</td><td>{e(r.why[:1].upper() + r.why[1:])}</td></tr>" for r in t.head(show).itertuples()]
        o.append("</tbody></table></div>")
    return "".join(o)


def _sizes(good, bumps):
    """How many finds could be planets by size. The upside-down dips show how many of those are false."""
    if "size_note" not in good or not good.object_size_jupiters.notna().any():
        return ""
    ok = bumps[bumps.verdict.str[0].isin(list("123"))]
    o = ('<h2>Could it be a planet, by size?</h2><p>The share of light lost and the size of the star give the least possible size of whatever crossed it. Nothing wider than about 2 Jupiters is known to be a planet. '
         'A small size does not prove a planet: brown dwarfs and the smallest stars are as wide as Jupiter, and a glancing eclipse looks small too.</p>'
         '<div class="t"><table><thead><tr><th>Size</th><th>Dips</th><th>Upside-down dips</th></tr></thead><tbody>')
    for k in ("planet size possible", "on the edge", "too big for a planet", "no size"):
        o += f"<tr><td>{k[:1].upper() + k[1:]}</td><td>{int((good.size_note == k).sum())}</td><td>{int((ok.size_note == k).sum())}</td></tr>"
    return o + "</tbody></table></div>"


def _marks(s):
    """The pass marks one section was searched with, in words."""
    m = s.get("pass_marks")
    return f"{m['single']:g} single, {m['repeat']:g} repeating" if m else "September rules" if s["mode"] == "visits" else "not recorded"


def gather(folder):
    """Every checked section's settings, and every dip tested, with what is needed to draw it."""
    S, T = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*", "candidates.csv"))):
        d = os.path.dirname(f)
        if not os.path.exists(os.path.join(d, "search.json")):
            continue                # a dated copy, not a camera section
        info = json.load(open(os.path.join(d, "search.json")))
        S.append(info)
        c = pd.read_csv(f, dtype={"curve": str, "known_as": str, "caution": str})
        h = pd.read_csv(os.path.join(d, "frames_used.csv"), parse_dates=["time"])
        hours = h.hours.values - h.hours.values[0]
        if len(c):
            c["_mid"] = (pd.to_datetime(c.middle_utc) - h.time.iloc[0]).dt.total_seconds() / 3600
            c["_hours"], c["_step"] = [hours] * len(c), info.get("curve_step", 1)
            T.append(c)
    if not S:
        raise FileNotFoundError("no checked sections in this folder yet")
    return S, pd.concat(T, ignore_index=True) if T else pd.DataFrame(columns=["kind", "verdict"])


def build(folder, say=print, freeze=False, show=40):
    S, C = gather(folder)
    # sections of neighboring fields can overlap: keep one row per star
    dip = C[C.kind == "dip"].sort_values(["verdict", "strength"], ascending=[True, False]) if len(C) else C
    good = dip[dip.verdict.str[0].isin(list("123"))] if len(dip) else dip
    if len(good) > 1:
        from scipy.spatial import cKDTree
        from .catalogs import flat
        pairs = cKDTree(flat(good.ra, good.dec, good.ra.median(), good.dec.median())).query_pairs(.2)
        good = good.drop(index=good.index[sorted({max(p) for p in pairs})])
    bumps = C[C.kind != "dip"] if len(C) else C
    bad = int(bumps.verdict.str[0].isin(list("123")).sum()) if len(bumps) else 0
    e = html.escape
    P = [f"<h1>{len(good)} dips passed the checks</h1><p>These are candidates, not discoveries. Most dips this size come from pairs of stars. A planet needs a dip that comes back on time, and then a check by other means.</p>",
         f"<p>As a test, the same search looked for upside-down dips, which planets cannot cause. {bad} of those passed the same checks, so expect at least about that many false dips in this list.</p>" if any(s["mode"] == "visits" or s["bumps"] for s in S) else ""]
    P.append(_sizes(good, bumps))
    for k, title in VERDICTS.items():
        g = good[good.verdict.str.startswith(k)] if len(good) else good
        if not len(g):
            continue
        P.append(f"<h2>{title}: {len(g)}</h2>" + (f'<p class="m">The strongest {show} are drawn. The table file has all of them.</p>' if len(g) > show else "") + '<div class="g">')
        for r in g.head(show).itertuples():
            cyc = f", every {r.cycle_days:.3f} days, seen {int(r.times_seen)} times" if np.isfinite(r.cycle_days) else ""
            plot = _plot(g.loc[r.Index], g.loc[r.Index, "_hours"], int(g.loc[r.Index, "_step"]))
            note = e(r.caution) if isinstance(r.caution, str) else ""
            size = ""
            if "size_note" in g and np.isfinite(r.object_size_jupiters):
                size = (f"<p>Blocked by something at least {r.object_size_from:.1f} to {r.object_size_to:.1f} Jupiters wide: <b>{e(r.size_note)}</b>. "
                        f"The star is about {r.star_size_suns:.1f} times the Sun's width{'' if r.star_place == 'center' else ' and nearer to us' if r.star_place != 'unclear' else ', distance unclear'}</p>")
            P.append(f"<div><h3>{e(r.name)}</h3><p>{r.depth_pct:.1f}% deep{cyc}. Magnitude {r.mag:.1f}. {r.ra:.5f}, {r.dec:.5f}</p>{plot}{size}<p>{note[:1].upper() + note[1:]}</p></div>")
        P.append("</div>")
    P.append('<h2>What was searched</h2><div class="t"><table><thead><tr><th>Section</th><th>Images</th><th>Hours watched</th><th>Pass marks</th><th>Stars searched</th><th>Dips found</th><th>Dips passed</th><th>Upside-down passed</th><th>Changing stars set aside</th></tr></thead><tbody>')
    P += [f"<tr><td>{e(s['section'])}</td><td>{s['images']}</td><td>{s['hours']:.1f}</td><td>{_marks(s)}</td><td>{s['searched']:,}</td><td>{s['dips']}</td><td>{s.get('dips_passed', '')}</td><td>{s.get('bumps_passed', '')}</td><td>{s['changing']:,}</td></tr>" for s in S]
    P.append("</tbody></table></div>")
    marks = {}
    for s in S:
        marks.setdefault(_marks(s), []).append(s["section"])
    if len(marks) > 1:
        P.append("<p><b>These sections were not all searched with the same pass marks,</b> so their numbers of dips cannot be compared directly.</p>")
    P.append(_badly(folder, S, e))
    R = [pd.read_csv(f) for f in glob.glob(os.path.join(folder, "*", "recovery.csv"))]
    if R:
        q = pd.concat(R)
        cols = [c for c in q if c.endswith("_pct") and not c.startswith("depth")]
        q = pd.concat([q[["depth_from_pct", "depth_to_pct", "planted"]], q[cols].mul(q.planted, axis=0)], axis=1).groupby(["depth_from_pct", "depth_to_pct"], as_index=False).sum()
        names = {"rule1_pct": "Found by the first rule", "both_rules_pct": "Found by either rule", "found_pct": "Found", "right_cycle_pct": "Found with the right cycle"}
        P.append("<h2>How many dips does it catch?</h2><p>Dips were added to the histories of real stars and searched again. Dips of every length and timing are included, some partly outside the watch.</p><div class='t'><table><thead><tr><th>Depth</th><th>Added</th>"
                 + "".join(f"<th>{names.get(c, c)}</th>" for c in cols) + "</tr></thead><tbody>")
        P += [f"<tr><td>{r.depth_from_pct:g} to {r.depth_to_pct:g}%</td><td>{int(r.planted):,}</td>" + "".join(f"<td>{r[c] / max(r.planted, 1):.1f}%</td>" for c in cols) + "</tr>" for _, r in q.iterrows()]
        P.append("</tbody></table></div>")
    if len(C) and C.catalogs.astype(str).str.startswith("not").any():
        P.append("<p><b>Some star catalogs could not be reached,</b> so known variable stars may still be in this list. Run the check step again later.</p>")
    page = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Roman dip search</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><main>{"".join(P)}</main></body></html>'
    open(os.path.join(folder, "report.html"), "w").write(page)
    drop = [c for c in C if c.startswith("_")]
    good.drop(columns=drop, errors="ignore").to_csv(os.path.join(folder, "candidates.csv"), index=False)
    C.drop(columns=drop, errors="ignore").to_csv(os.path.join(folder, "everything_tested.csv"), index=False)
    say(f"{len(good)} candidates, {bad} upside-down dips passed. Wrote report.html and candidates.csv in {folder}")
    if freeze:
        d = os.path.join(folder, "final-lists-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H%M"))
        first, n = d, 2
        while os.path.exists(d):        # two lists in one minute: never touch the earlier one
            d, n = f"{first}-{n}", n + 1
        os.makedirs(d)
        lines = ["Saved before comparing with anyone else's results. Do not change these files.", ""]
        for f in ("candidates.csv", "everything_tested.csv"):
            shutil.copy(os.path.join(folder, f), d)
            lines.append(f"{f}  sha256 {hashlib.sha256(open(os.path.join(d, f), 'rb').read()).hexdigest()}")
        lines += ["", "Pass marks (strength a dip needed):"] + [f"{m}: {', '.join(k)}" for m, k in marks.items()]
        open(os.path.join(d, "README.txt"), "w").write("\n".join(lines) + "\n")
        say(f"saved a dated copy in {d}")
    return good
