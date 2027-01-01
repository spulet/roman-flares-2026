"""Prepares finds for publishing: everything another person needs to check them, in one folder. It writes files only. It cannot post, upload or send.

  make    from a weekly list of the season:  python -m planetsearch share make --season P:\\roman-season-2027 --ids R00012,R00034 --to FOLDER
          from any table of finds:           python -m planetsearch share make --table finds.csv --sections FOLDER --to FOLDER
  known   look again on every outside list, on the day of posting:  python -m planetsearch share known --to FOLDER
  check   is the folder complete, current and free of private details?  python -m planetsearch share check --to FOLDER

A table needs: name, section, star, ra, dec, mag, kind (flare, dip or other), change_pct (+ brighter, - fainter), from_utc, to_utc (the event).
Every folder starts with a HOLD note. The owner decides what is posted and posts it."""
import gc
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import archive, catalogs
from .files import whole
from .measure import Section

HOLD = "HOLD - NOT SENT.txt"
NEED = ["name", "section", "star", "ra", "dec", "mag", "kind", "change_pct", "from_utc", "to_utc"]
FRESH = 24.                 # hours an outside check stays good
REACH, REACH_GAIA = 2., 1.  # arcseconds: anything closer on an outside list must be explained. Gaia is exact and full of ordinary stars, so 1 is enough there
SKYDEX = "https://codeload.github.com/macrogrants/skydex/tar.gz/HEAD"
FILL = "[FILL IN"
MJD0 = pd.Timestamp("1858-11-17")


# ---------- brightness over time ----------

class Own(Section):
    """A measured section whose working copies go to a separate folder, so that a search running at the same time is not disturbed."""
    def __init__(self, folder, tmp):
        super().__init__(folder)
        self.tmp = tmp

    def path(self, *a):
        return os.path.join(self.tmp, *a[1:]) if a[0] == "tmp" else super().path(*a)


def light(section, stars, say=print):
    """{star: table} for stars numbered as in the search. Brightness is relative: 1 is the star's usual level."""
    from . import marks, season as S
    H = S.Histories(section, say)
    stars = np.asarray(stars, int)
    raw, big, small = H._clean(stars, 1), H.block(stars), H.block(stars, a=0)
    noise = S._noise(big, H.hours)
    bad = marks.Marks(section, H.frames, H.star).rows(stars) if not marks.missing(section) else None
    up = lambda m: 10 ** (-.4 * m)
    t = pd.to_datetime(H.frames.time, format="ISO8601")
    out = {}
    for k, s in enumerate(stars):
        out[int(s)] = pd.DataFrame(dict(
            image=H.frames.exposure.values, start_utc=t.dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3].values, start_mjd_utc=((t - MJD0) / pd.Timedelta(days=1)).round(7).values,
            hours=H.hours.round(5), brightness=up(big[k]).round(5), error=round(float(noise[k]) / 1.0857, 5), brightness_small_circle=up(small[k]).round(5),
            before_pattern_removal=up(raw[k]).round(5), faulty_or_overexposed_pixel="" if bad is None else bad[k].astype(int)))
    return out


def second(section, row, images, threads=16):
    """The same star measured another way: the light fitted by the Roman project's own program, from its star list of each image, against steady neighbors.
    Only the sky position and the images are shared with the first measurement."""
    c = np.cos(np.radians(row.dec))

    def one(x):
        try:
            L = archive.read_list(section.keys(x)[1], want=["x_psf", "y_psf", "ra_psf", "dec_psf", "psf_flux"])
        except (archive.Missing, ValueError, KeyError, OSError):
            return None
        d = np.hypot((L["ra_psf"] - row.ra) * c, L["dec_psf"] - row.dec) * 3600
        k = d < 60
        return np.c_[(L["ra_psf"][k] - row.ra) * c * 3600, (L["dec_psf"][k] - row.dec) * 3600, L["psf_flux"][k]]
    with ThreadPoolExecutor(threads) as ex:
        P = list(ex.map(one, images))
    good = [p for p in P if p is not None and len(p) > 60]
    if len(good) < .5 * len(images):
        return None
    base = good[len(good) // 2]
    F = np.full((len(images), len(base) + 1), np.nan)
    for i, p in enumerate(P):
        if p is not None and len(p):
            d, j = cKDTree(p[:, :2]).query(np.r_[base[:, :2], [[0, 0]]], distance_upper_bound=.12)
            F[i, d < .12] = p[j[d < .12], 2]
    me, R = F[:, -1], F[:, :-1]
    level = np.nanmedian(me)
    m = np.nanmedian(R, 0)
    use = (np.isfinite(R).mean(0) > .9) & (m > .5 * level) & (m < 30 * level) & (np.hypot(base[:, 0], base[:, 1]) > .5)
    if use.sum() < 20 or np.isfinite(me).mean() < .5:
        return None
    R = R[:, use] / m[use]
    for _ in range(3):                                      # steady neighbors only
        z = np.nanmedian(R, 1)
        s = 1.4826 * np.nanmedian(np.abs(R / z[:, None] - 1), 0)
        R = R[:, s <= np.nanquantile(s, .8)] if R.shape[1] > 40 else R
    y = me / level / np.nanmedian(R, 1)
    return pd.DataFrame(dict(image=images, brightness=(y / np.nanmedian(y)).round(5), neighbors=R.shape[1]))


def height(y, t, a, b, quiet):
    """Change during the event against quiet times, in percent, with its error."""
    inn = (t >= a) & (t <= b) & np.isfinite(y)
    out = quiet & np.isfinite(y)
    if inn.sum() < 3 or out.sum() < 6:
        return np.nan, np.nan
    s = 1.4826 * np.median(np.abs(y[out] - np.median(y[out])))
    return 100 * (np.median(y[inn]) / np.median(y[out]) - 1), 125 * s * np.sqrt(1 / inn.sum() + 1 / out.sum())


def windows(row, t):
    """Event and quiet times. A flare fades slowly, so its quiet time is before it; other events are compared with both sides."""
    a, b = pd.Timestamp(row.from_utc), pd.Timestamp(row.to_utc)
    w = b - a
    near = (t > a - 6 * w - pd.Timedelta(hours=1)) & (t < b + 6 * w + pd.Timedelta(hours=1))
    before, after = t < a - .1 * w, t > b + (.5 * w if row.kind != "flare" else 1e3 * w)
    return a, b, near & (before | after)


def compare(ours, other, row):
    t = pd.to_datetime(ours.start_utc)
    a, b, q = windows(row, t)
    h1, e1 = map(float, height(ours.brightness.values, t, a, b, q.values))
    if other is None:
        return dict(name=row["name"], ours_pct=h1, ours_error=e1, second_pct=np.nan, second_error=np.nan, agrees="could not be measured")
    y = ours[["image"]].merge(other, on="image", how="left").brightness.values
    h2, e2 = height(y, t, a, b, q.values)
    if not np.isfinite(h1 + h2):
        say = "could not be measured"
    else:
        clear, same = h2 * np.sign(h1) > 4 * e2, abs(h1 - h2) < max(3 * np.hypot(e1, e2), .35 * abs(h1))
        say = "yes" if clear and same else "seen, but a different size" if clear else "same size, but too noisy to be sure" if same else "NO"
    return dict(name=row["name"], ours_pct=h1, ours_error=e1, second_pct=h2, second_error=e2, agrees=say)


# ---------- is it known? ----------

def _get(url, data=None, wait=60):
    q = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode() if data else None, headers={"User-Agent": "python-astronomy-lookup"})
    with urllib.request.urlopen(q, timeout=wait) as r:
        return r.read().decode("utf8", "replace")


def _tap(urls, adql, first):
    """A question to one of the star databases. An error page or a cut-off answer raises an error: it must never look like an empty sky."""
    err = None
    for u in urls:
        try:
            t = pd.read_csv(io.StringIO(_get(u, dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql, format="csv", query=adql) if "ipac.caltech.edu/TAP" not in u else dict(query=adql, format="csv"))))
            if first not in t.columns:
                raise IOError("an answer that is not a table")
            return t
        except Exception as e:
            err = e
    raise IOError(str(err)[:120])


def _simbad(ra, dec, r):
    t = _tap(["https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.idia.ac.za/simbad/sim-tap/sync"],
             f"SELECT TOP 500 main_id,otype,ra,dec FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{r / 3600:.6f}))", "main_id")
    return [(f"{a} ({b})", x, y) for a, b, x, y in zip(t.main_id, t.otype, t.ra, t.dec)]


def _ned(ra, dec, r):
    t = _tap(["https://ned.ipac.caltech.edu/tap/sync"],
             f"SELECT TOP 500 prefname,prefphytype,ra,dec FROM NEDTAP.objdir WHERE CONTAINS(POINT('J2000',ra,dec),CIRCLE('J2000',{ra:.6f},{dec:.6f},{r / 3600:.6f}))=1", "prefname")
    return [(str(a), x, y) for a, x, y in zip(t.prefname, t.ra, t.dec)]


def _planets(ra, dec, r):
    out = []
    for table, col in (("pscomppars", "pl_name"), ("toi", "toi"), ("ml", "pl_name")):
        t = _tap(["https://exoplanetarchive.ipac.caltech.edu/TAP/sync"], f"select {col} as nm,ra,dec from {table} where dec between {dec - r / 3600:.6f} and {dec + r / 3600:.6f}", "nm")
        out += [(f"{table} {a}", x, y) for a, x, y in zip(t.nm, t.ra, t.dec)]
    return out


def _vizier(name):
    def f(ra, dec, r):
        t = catalogs._known(name, ra, dec, r / 60)
        if not len(t):
            return []
        a, b = t.columns[:2]
        label = t.Name.astype(str).str.strip() + " (" + t.Type.astype(str).str.strip() + ")" if name == "vsx" else "Gaia star, G " + t.Gmag.astype(str).str.strip() + t.VarFlag.astype(str).str.strip().map(lambda v: ", variable" if v == "VARIABLE" else "")
        return list(zip(label, pd.to_numeric(t[a], errors="coerce"), pd.to_numeric(t[b], errors="coerce")))
    return f


# every list, with a place where it must find something: a list that misses its own known object is not trusted that day
LISTS = {"SIMBAD": (_simbad, (187.705930, 12.391123)), "NED": (_ned, (187.705930, 12.391123)), "NASA Exoplanet Archive": (_planets, (80.451368, -69.988218)),
         "Variable Star Index": (_vizier("vsx"), (34.836617, -2.977638)), "Gaia": (_vizier("gaia"), (34.836617, -2.977638))}


def _gaia_says(d, n):
    """Most stars are in Gaia. That alone does not make a find known; being called variable there does."""
    return "nothing" if d >= REACH_GAIA else "SOMETHING THERE" if "variable" in n else "an ordinary star"


def _nearest(hits, ra, dec):
    d = [(float(np.hypot((x - ra) * np.cos(np.radians(dec)), y - dec) * 3600), n) for n, x, y in hits if np.isfinite(x + y)]
    return min(d) if d else (np.inf, "")


_HMS = re.compile(r"(?<![\d.])(\d\d)[:h ]\s?(\d\d)[:m ]\s?(\d\d(?:\.\d+)?)s?[^\d+\-\u2212]{1,12}([+\-\u2212])(\d\d)[:d\u00b0 ]\s?(\d\d)[:m' ]\s?(\d\d(?:\.\d+)?)")
_JNAME = re.compile(r"J(\d\d)(\d\d)(\d\d(?:\.\d+)?)([+\-\u2212])(\d\d)(\d\d)(\d\d(?:\.\d+)?)")


def positions(text, P, r):
    """Every position written in a text within r arcseconds of the places P (rows of ra, dec): decimal degrees side by side, or hours, minutes and seconds.
    Returns [(distance, which place)]."""
    P = np.atleast_2d(P)
    heads = set()
    for ra, dec in P:
        k = r / 3600 / max(np.cos(np.radians(dec)), .01)
        heads |= {f"{n / 100:.2f}" for n in range(int(np.floor((ra - k) * 100)), int(np.floor((ra + k) * 100)) + 1)}
    Q = []
    if any(h in text for h in heads):
        for m in re.finditer(r"(?<![\d.])(?:" + "|".join(re.escape(h) for h in sorted(heads)) + r")\d+", text):
            for v in re.findall(r"[-\u2212]?\d+\.\d{3,}", text[m.end():m.end() + 60])[:2]:
                Q.append((float(m[0]), float(v.replace("\u2212", "-"))))
    hours = sorted({f"{int(((ra + e) % 360) / 15):02d}" for ra, _ in P for e in (-.05, .05)})
    for lead, rx in (("J", _JNAME), ("", _HMS)):
        for h in hours:
            for m in re.finditer((r"J" if lead else r"(?<![\d.])") + h + (r"\d{4}" if lead else r"[:h ]\s?\d\d[:m ]"), text):
                g = rx.match(text, m.start())
                if g:
                    h_, a, s, sign, d, p, q = g.groups()
                    Q.append((15 * (int(h_) + int(a) / 60 + float(s) / 3600), (1 if sign == "+" else -1) * (int(d) + int(p) / 60 + float(q) / 3600)))
    if not Q:
        return []
    Q = np.array(Q)
    D = np.hypot((Q[:, None, 0] - P[None, :, 0]) * np.cos(np.radians(P[None, :, 1])), Q[:, None, 1] - P[None, :, 1]) * 3600
    return sorted((float(D[i, j]), int(j)) for i, j in zip(*np.where(D <= r)))


def skydex(rows, r=10., file=None, say=print):
    """Read all of Skydex's public text files, as they are now, and find every position near these. Returns {name: [(distance, file)]} and how much was read."""
    tmp = None
    if file is None:
        fd, tmp = tempfile.mkstemp(suffix=".tgz")
        os.close(fd)
        with urllib.request.urlopen(urllib.request.Request(SKYDEX, headers={"User-Agent": "python-astronomy-lookup"}), timeout=120) as a, open(tmp, "wb") as b:
            shutil.copyfileobj(a, b, 1 << 22)
        file = tmp
    out, n, big, places = {q["name"]: [] for _, q in rows.iterrows()}, 0, 0, 0
    P, names = rows[["ra", "dec"]].values.astype(float), list(rows["name"])
    try:
        with tarfile.open(file, "r|gz") as z:
            for m in z:
                if not m.isfile() or not re.search(r"\.(md|csv|tsv|json|jsonl|txt|psv|yml|yaml|html|py|ecsv|dat|tbl)$", m.name, re.I):
                    continue
                if m.size > 8e6:
                    big += 1
                    continue
                text = z.extractfile(m).read().decode("utf8", "replace")
                n += 1
                places += "ra_deg" in text
                for d, j in positions(text, P, r):
                    out[names[j]].append((round(d, 2), m.name.split("/", 1)[-1]))
    finally:
        if tmp:
            os.remove(tmp)
    if n < 200 or places < 50:
        raise IOError(f"only {n} files, {places} with positions: the copy looks incomplete")
    return out, f"{n:,} files read, {big} over 8 MB skipped"


def papers(words):
    """Recent arXiv papers and Zenodo records that mention these words. They cannot be searched by position, so a person reads the titles."""
    import xml.etree.ElementTree as ET
    out = []
    try:
        q = urllib.parse.quote(" AND ".join(f'all:"{w}"' for w in words))
        x = ET.fromstring(_get(f"https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=descending&max_results=40"))
        a = "{http://www.w3.org/2005/Atom}"
        out += [("arXiv", e.find(a + "published").text[:10], " ".join(e.find(a + "title").text.split()), e.find(a + "id").text) for e in x.iter(a + "entry")]
        if not out:
            out.append(("arXiv", "", "no paper has all these words", ""))
    except Exception as e:
        out.append(("arXiv", "", f"NOT CHECKED: {str(e)[:80]}", ""))
    try:
        z = json.loads(_get("https://zenodo.org/api/records?" + urllib.parse.urlencode(dict(q=" AND ".join(f'"{w}"' for w in words), size=25, sort="mostrecent"))))["hits"]["hits"]
        out += [("Zenodo", h["metadata"].get("publication_date", ""), h["metadata"]["title"], h.get("doi_url") or h["links"].get("self_html", "")) for h in z] or [("Zenodo", "", "no record has all these words", "")]
    except Exception as e:
        out.append(("Zenodo", "", f"NOT CHECKED: {str(e)[:80]}", ""))
    return pd.DataFrame(out, columns=["where", "date", "title", "link"])


def known(rows, folder, words, say=print, r=10., with_skydex=True):
    """Look on every outside list. 'Not checked' is written down as such, never as 'nothing found'."""
    now = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M")
    out = []
    for name, (f, there) in LISTS.items():
        try:
            if name == "Gaia" and os.path.exists(os.path.join(folder, "gaia-nearby.csv")):
                raise IOError("the saved copy is used")
            if _nearest(f(*there, r), *there)[0] > r:
                raise IOError("it did not find its own test object")
        except Exception as e:
            saved = os.path.join(folder, "gaia-nearby.csv")
            if name == "Gaia" and os.path.exists(saved):        # this list never changes, so the copy that the search used is as good and always answers
                G = pd.read_csv(saved)
                for _, q in rows.iterrows():
                    g = G[G.name == q["name"]]
                    d, n = _nearest(list(zip(g.label, g.ra, g.dec)), q.ra, q.dec)
                    out.append(dict(name=q["name"], source=name, checked_utc=now, answer=_gaia_says(d, n), nearest_arcsec=round(d, 2) if d <= r else np.nan, nearest=(n if d <= r else f"nothing within {r:g}") + " (Gaia DR3, the copy saved for the search)"))
                say("  Gaia: done, from the copy saved for the search")
                continue
            out += [dict(name=q["name"], source=name, checked_utc=now, answer="NOT CHECKED", nearest_arcsec=np.nan, nearest=str(e)[:120]) for _, q in rows.iterrows()]
            say(f"  {name}: not available ({str(e)[:80]})")
            continue
        for _, q in rows.iterrows():
            try:
                d, n = _nearest(f(q.ra, q.dec, r), q.ra, q.dec)
                out.append(dict(name=q["name"], source=name, checked_utc=now, answer=_gaia_says(d, n) if name == "Gaia" else "SOMETHING THERE" if d < REACH else "nothing", nearest_arcsec=round(d, 2) if d <= r else np.nan, nearest=n if d <= r else f"nothing within {r:g}"))
            except Exception as e:
                out.append(dict(name=q["name"], source=name, checked_utc=now, answer="NOT CHECKED", nearest_arcsec=np.nan, nearest=str(e)[:120]))
            time.sleep(.3)
        say(f"  {name}: done")
    if with_skydex:
        try:
            S, note = skydex(rows, r, say=say)
            for nm, h in S.items():
                h = sorted(h)
                first = {}
                for d, p in h:
                    first.setdefault(p, d)
                near = "; ".join(f'{d}" in {p}' for p, d in list(first.items())[:5]) if h else f"nothing within {r:g}"
                out.append(dict(name=nm, source="Skydex", checked_utc=now, answer="SOMETHING THERE" if h and h[0][0] < REACH else "nothing", nearest_arcsec=h[0][0] if h else np.nan, nearest=near[:600]))
            say(f"  Skydex: {note}")
        except Exception as e:
            out += [dict(name=q["name"], source="Skydex", checked_utc=now, answer="NOT CHECKED", nearest_arcsec=np.nan, nearest=str(e)[:120]) for _, q in rows.iterrows()]
            say(f"  Skydex: not available ({str(e)[:80]})")
    K = pd.DataFrame(out).sort_values(["name", "source"])
    with whole(os.path.join(folder, "known-objects-check.csv")) as part:
        K.to_csv(part, index=False)
    with whole(os.path.join(folder, "papers-to-read.csv")) as part:
        papers(words).to_csv(part, index=False)
    return K


def keep_gaia(rows, sections, folder, r=30.):
    """Gaia stars near each find, from the copy that the search used. Nothing is written if a section has no copy."""
    out = []
    for _, q in rows.iterrows():
        f = os.path.join(str(sections[q.section]), "known_gaia.csv")
        if not os.path.exists(f):
            return
        t = pd.read_csv(f)
        if len(t) < 1000:
            return
        x, y = (pd.to_numeric(t[c], errors="coerce") for c in t.columns[:2])
        k = np.hypot((x - q.ra) * np.cos(np.radians(q.dec)), y - q.dec) * 3600 < r
        out.append(pd.DataFrame(dict(name=q["name"], label="Gaia star, G " + t.Gmag[k].astype(str) + np.where(t.VarFlag[k].astype(str).str.strip() == "VARIABLE", ", variable", ""), ra=x[k], dec=y[k])))
    pd.concat(out).to_csv(os.path.join(folder, "gaia-nearby.csv"), index=False)


# ---------- the folder ----------

PRIVATE = [(re.compile(r"[A-Za-z]:[\\/]+(?:Users|Document|260008|roman-)[^\s'\"`)]*", re.I), "a path on this computer"), (re.compile(r"[\w.+-]+@(?:gmail|outlook|hotmail|yahoo|icloud)\.\w+", re.I), "an email address"),
           (re.compile(r"AKIA[0-9A-Z]{16}|ghp_\w{30,}|BEGIN [A-Z ]*PRIVATE KEY"), "a key or password")]
TEXT = (".py", ".md", ".txt", ".csv", ".json", ".yml", ".cmd", ".sh")


def clean_code(text):
    """Take the paths of this computer out of a script. ROMAN_HOME names the folder that holds `planet-search` and `results`."""
    text = re.sub(r"(['\"])[A-Za-z]:/260008_Distant_Object_ID/\1", "(__import__('os').environ.get('ROMAN_HOME', '.').rstrip('/') + '/')", text)
    return text


MIT = """MIT License

Copyright (c) {year} {who}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def copy_code(folder, extra=()):
    """This program (without tests of private folders, server settings or caches) and any scripts used with it."""
    here = os.path.dirname(os.path.abspath(__file__))
    to = os.path.join(folder, "code", "planet-search")
    os.makedirs(os.path.join(to, "planetsearch"), exist_ok=True)
    for f in sorted(os.listdir(here)):
        if f.endswith((".py", ".json", ".npy")):
            shutil.copy(os.path.join(here, f), os.path.join(to, "planetsearch", f))
    r = os.path.join(here, "..", "requirements.txt")
    if os.path.exists(r):
        shutil.copy(r, to)
    with open(os.path.join(folder, "code", "LICENSE"), "w", encoding="utf8") as b:
        b.write(MIT.format(year=pd.Timestamp.now().year, who=FILL + ": your name]"))
    for f in extra:
        with open(f, encoding="utf8") as a, open(os.path.join(folder, "code", os.path.basename(f)), "w", encoding="utf8") as b:
            b.write(clean_code(a.read()))


def _chart(t, n=1500):
    """The brightness table made short enough for a web chart: plain averages of neighboring images."""
    t = t.dropna(subset=["brightness"])
    k = -(-len(t) // n)
    g = np.arange(len(t)) // k
    a = t.groupby(g).agg(hours=("hours", "mean"), brightness=("brightness", "mean"), error=("error", "first"), images=("hours", "size"))
    a["error"] = a.error / a.images**.5
    return a.round(5)


def skydex_page(q, about, known_rows):
    """A draft page in Skydex's own layout. Blanks are marked and `check` will not pass until they are filled."""
    K = known_rows[known_rows.name == q["name"]]
    s = lambda v: json.dumps(str(v), ensure_ascii=False)
    own = about.get("pages", {}).get(q["name"], {})
    say = lambda k, what: own.get(k, f"{FILL}: {what}]")
    checked = "; ".join(f"{r.source}: {r.answer}" for r in K.itertuples())
    word = dict(flare="star flare", dip="exoplanet transit").get(q.kind, "variable star")
    return f"""---
id: {about['id']}-{q['name'].lower()}
name: {s(q['name'] + ' (candidate)')}
short_description: {s(say('short', 'one plain sentence, up to 120 characters'))}
claim: {s(say('claim', 'what was seen, the key number, and the word candidate'))}
claim_type: new discovery
kind: {word}
moving: false
discoverer: {s(FILL + ': your name (@your-GitHub-name)]')}
discovered_date: "{about['date']}"
viewer: data-plot
coords:
  ra_deg: {q.ra}
  dec_deg: {q.dec}
summary_rows:
  - label: change in brightness
    value: "{q.change_pct:+g}%"
  - label: event starts (UTC)
    value: {s(str(q.get("start_utc", q.from_utc))[:16])}
  - label: magnitude (F146)
    value: "{q.mag}"
reproduce:
  command: null
  files: []
credit:
  observed_by: "NASA Nancy Grace Roman Space Telescope, program {about['program']}"
  measured_by: "planetsearch (code in the linked package)"
  found_by: {s('a search directed by ' + FILL + ': your name]')}
data:
  survey: "Roman Space Telescope, Wide Field Instrument, F146"
  release: "public archive (stpubdata), as of {about['date']}"
  usage_rules: "public"
known_check:
  date: "{str(K.checked_utc.max())[:10]}"
  sources: {json.dumps(sorted(K.source.unique().tolist()))}
  result: {s(checked)}
reported_to: "not yet"
---

<!-- The chart is added by Skydex's own scripts/chart.py from chart-{q['name']}.csv (hours, brightness, error). Do not type points in by hand. -->

## Plain-language summary
{say('summary', '2 sentences')}

## Introduction
{say('introduction', '1-2 sentences')}

## Methods
{say('methods', '2-3 sentences') if own else about['methods']}

## Results
{say('results', '2-3 sentences, from candidates.csv and second-measurement.csv')}

## Discussion
{say('discussion', '2-3 sentences') if own else about['caveats']}
"""


def zenodo(rows, about):
    """What to type into Zenodo's upload form, as a file to copy from."""
    return dict(title=about["title"], upload_type="dataset", publication_date=FILL + ": the day you publish]", creators=[dict(name=FILL + ": your name, last name first]", affiliation="Independent", orcid=FILL + ": optional, or delete]")],
                description=about["description"], license="cc-by-4.0", keywords=["Roman Space Telescope", *sorted({dict(flare="stellar flares", dip="exoplanet candidates").get(k, "variable stars") for k in rows.kind}), "candidates", "time-domain astronomy"],
                version="1", access_right="open", notes=about["ai"] + " Text and tables are under CC BY 4.0; any programs in the code folder are under the MIT License.", related_identifiers=about.get("related", []))


AI = (""
      "All entries are candidates, not confirmed discoveries.")


def make(rows, sections, folder, about, code=(), say=print, with_known=True, with_code=True):
    """rows: the table of finds. sections: {section name: folder}. about: words for the pages; see `season_about`."""
    lost = [c for c in NEED if c not in rows]
    if lost:
        raise ValueError(f"the table has no column {lost}")
    if os.path.exists(folder) and os.listdir(folder):
        raise FileExistsError(f"{folder} is not empty; use a new dated folder")
    for d in ("light", "skydex-draft"):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    p = lambda *a: os.path.join(folder, *a)
    open(p(HOLD), "w").write("Draft. Nothing in this folder has been published, uploaded or sent. The owner decides what is posted and posts it.\n")
    rows = rows.reset_index(drop=True)
    say("brightness over time")
    two = []
    for sec, g in rows.groupby("section", sort=False):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(folder)), prefix="working-", ignore_cleanup_errors=True) as tmp:
            s = Own(sections[sec], tmp)
            L = light(s, g.star, lambda *a: None)
            gc.collect()                                    # lets go of the working files
        for _, q in g.iterrows():
            t = L[int(q.star)]
            o = second(s, q, list(t.image))
            two.append(compare(t, o, q))
            t["brightness_second_method"] = np.nan if o is None else t[["image"]].merge(o, on="image", how="left").brightness.values
            t.to_csv(p("light", q["name"] + ".csv"), index=False)
            _chart(t).to_csv(p("skydex-draft", f"chart-{q['name']}.csv"), index=False)
            say(f"  {q['name']}: this analysis {two[-1]['ours_pct']:.2f}%, second method {two[-1]['second_pct']:.2f}%, agrees: {two[-1]['agrees']}")
    pd.DataFrame(two).round(3).to_csv(p("second-measurement.csv"), index=False)
    rows.to_csv(p("candidates.csv"), index=False)
    with open(p("about.json"), "w", encoding="utf8") as f:
        json.dump(about, f, indent=1, ensure_ascii=False)
    if with_code:
        copy_code(folder, code)
    keep_gaia(rows, sections, folder)
    if with_known:
        say("outside lists")
        K = known(rows, folder, about["words"], say)
    else:
        K = pd.DataFrame([dict(name=n, source="none", checked_utc="", answer="NOT CHECKED", nearest_arcsec=np.nan, nearest="") for n in rows.name])
        K.to_csv(p("known-objects-check.csv"), index=False)
    for _, q in rows.iterrows():
        if str(q.get("earlier_post", "none")) in ("none", "nan", ""):       # finds that others posted first are credited, not posted again
            open(p("skydex-draft", q["name"] + ".md"), "w", encoding="utf8").write(skydex_page(q, about, K))
    json.dump(zenodo(rows, about), open(p("zenodo-form.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
    open(p("README.md"), "w", encoding="utf8").write(readme(rows, about, pd.DataFrame(two), with_code))
    sums(folder)
    return check(folder, say)


def readme(rows, about, two, with_code=True):
    T = lambda d: "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join("" if v is None or v != v else str(v) for v in r) + " |" for r in d.itertuples(index=False, name=None))
    show = rows[[c for c in ("name", "ra", "dec", "mag", "kind", "change_pct", "from_utc", "to_utc", "note", "earlier_post") if c in rows]]
    return f"""# {about['title']}

{about['description']}

**{AI}**

## The candidates

{T(show)}

Positions are in degrees (ICRS). Times are the start of an image, in UTC. `change_pct` is how much the star brightened (+) or dimmed (-).

## Measured a second way

The same stars, from the Roman project's own star lists (light fitted by its program) compared with steady neighbors. It uses the same images, so it checks the measuring, not the camera.

{T(two.round(2))}

## How they were found

{about['methods']}

## What could be wrong

{about['caveats']}

## Credit

{about['credit']}

Images: NASA's Nancy Grace Roman Space Telescope, from the public archive at STScI.

## License

Text and tables: CC BY 4.0.{" The programs in `code/`: MIT License, see `code/LICENSE`." if with_code else ""}

## Files

| File | What |
|---|---|
| `candidates.csv` | the table above, in full |
| `light/` | brightness over time, one file per star; every image is named, so the originals can be downloaded |
| `second-measurement.csv` | the comparison above |
| `known-objects-check.csv` | every outside list, when it was asked, and what it said |
{"| `code/` | the programs; `code/HOW-TO-REPEAT.md` says how to run them |" if with_code else "| (no code) | the programs are not included yet; the method is described above |"}
| `SHA256SUMS.txt` | checksums of all files |
"""


def files(folder):
    for d, _, F in os.walk(folder):
        for f in sorted(F):
            yield os.path.join(d, f)


def sums(folder):
    out = [f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()}  {os.path.relpath(f, folder).replace(os.sep, '/')}" for f in files(folder) if os.path.basename(f) not in ("SHA256SUMS.txt", HOLD)]
    open(os.path.join(folder, "SHA256SUMS.txt"), "w").write("\n".join(out) + "\n")


def check(folder, say=print):
    """What still stands between this folder and being ready to post. An empty list means ready for the owner to decide."""
    p = lambda *a: os.path.join(folder, *a)
    out, rows = [], pd.read_csv(p("candidates.csv"))
    for f in files(folder):
        if f.endswith(TEXT) or os.path.basename(f) == "LICENSE":
            text, rel = open(f, encoding="utf8", errors="replace").read(), os.path.relpath(f, folder)
            if FILL in text and (not rel.startswith("code") or os.path.basename(f) == "LICENSE") and rel != "about.json":
                out.append(f"{rel}: {text.count(FILL)} blanks to fill in")
            if os.path.basename(f) != "share.py":
                out += [f"{rel}: contains {what}" for rx, what in PRIVATE if rx.search(text)]
    K = pd.read_csv(p("known-objects-check.csv"))
    no = K[K.answer == "NOT CHECKED"]
    if len(no):
        out.append("not checked on: " + ", ".join(sorted(no.source.unique())))
    old = pd.to_datetime(K.checked_utc, errors="coerce").min()
    if old == old and (pd.Timestamp.now("UTC").tz_localize(None) - old).total_seconds() > FRESH * 3600:
        out.append("the outside lists were checked more than a day ago; run `share known` again")
    has = rows.set_index("name").get("earlier_post", pd.Series(dtype=str))
    told = rows.set_index("name").get("known_note", pd.Series(dtype=str))
    for r in K[K.answer == "SOMETHING THERE"].itertuples():
        a, b = (str(x.get(r.name, "none")) for x in (has, told))
        if a in ("none", "nan", "") and b in ("none", "nan", ""):
            out.append(f"{r.name}: {r.source} has something {r.nearest_arcsec} arcsec away ({str(r.nearest)[:90]}); explain it in the columns earlier_post or known_note, or drop the find")
    for r in pd.read_csv(p("second-measurement.csv")).itertuples():
        if r.agrees != "yes":
            out.append(f"{r.name}: the second measurement does not settle it ({r.agrees})")
    for q in rows.itertuples():
        if not os.path.exists(p("light", q.name + ".csv")):
            out.append(f"{q.name}: no brightness table")
    code = os.path.isdir(p("code"))                          # code may be left out on purpose
    if code and not os.path.exists(p("code", "HOW-TO-REPEAT.md")):
        out.append("code/HOW-TO-REPEAT.md is missing")
    if code and not os.path.exists(p("code", "repeat-test.txt")):
        out.append("the code has not been tested from a fresh copy (code/repeat-test.txt)")
    listed = {x.split("  ", 1)[1]: x.split("  ", 1)[0] for x in open(p("SHA256SUMS.txt")).read().splitlines()} if os.path.exists(p("SHA256SUMS.txt")) else {}
    for f in files(folder):
        rel = os.path.relpath(f, folder).replace(os.sep, "/")
        if os.path.basename(f) not in ("SHA256SUMS.txt", HOLD, "TO-DO.txt") and listed.get(rel) != hashlib.sha256(open(f, "rb").read()).hexdigest():
            out.append(f"{rel}: changed since the checksums were made; run `share sums`")
    open(p("TO-DO.txt"), "w", encoding="utf8").write("Before this can be posted:\n" + "\n".join("- " + x for x in out) + "\n" if out else "Every check passed. The owner decides whether to post it.\n")
    say(f"{len(out)} things to do before posting" if out else "ready for the owner to decide")
    return out


# ---------- from the season's weekly list ----------

def season_rows(out, ids):
    """Finds from the newest weekly list, as rows for `make`."""
    w = os.path.join(out, "weekly")
    lists = sorted(f for f in os.listdir(w) if f.endswith(".csv"))
    if not lists:
        raise FileNotFoundError("there is no weekly list yet")
    t = pd.read_csv(os.path.join(w, lists[-1]))
    lost = sorted(set(ids) - set(t.id))
    if lost:
        raise ValueError(f"not on the list of {lists[-1][:-4]}: {', '.join(lost)}")
    t = t.set_index("id").loc[list(ids)].reset_index()
    mid, half = pd.to_datetime(t.middle_utc), pd.to_timedelta(t.length_hours / 2 * .8, unit="h")
    return pd.DataFrame(dict(name="RMW-" + t.id, section=t.section, star=t.star, ra=t.ra, dec=t.dec, mag=t.mag, kind="dip", change_pct=-t.depth_pct, from_utc=(mid - half).dt.strftime("%Y-%m-%d %H:%M"), to_utc=(mid + half).dt.strftime("%Y-%m-%d %H:%M"),
                             note=t.reason, cycle_days=t.cycle_days, times_seen=t.times_seen, length_hours=t.length_hours, level=t.level, object_size_jupiters=t.object_size_jupiters, earlier_post="none", weekly_list=lists[-1][:-4]))


def season_about(rows, program):
    day = pd.Timestamp.now().strftime("%Y-%m-%d")
    return dict(id="roman-mw-" + day, date=day, program=str(program), words=["Roman Space Telescope", "transit"], title=f"Candidate dips in stars seen by the Roman Space Telescope, {day}",
                description=f"{len(rows)} candidate dimmings, possibly planets crossing their stars, in public Roman Space Telescope images of the Milky Way center (program {program}).",
                methods="Light was added up in two circle sizes in every public F146 image, camera patterns shared by steady stars were removed, and each star was searched for single and repeating dips. The same search was run upside down, as a count of false finds, and dips were planted in real stars to count how many are recovered. Every find was checked in the images for faulty pixels and for light from a neighbor. "
                        + FILL + ": this week's upside-down count and planted-dip recovery, from the weekly report]",
                caveats="A pair of stars that eclipse each other, or one hidden behind a brighter star, can look like a planet. The sizes assume a star size worked out from its color and brightness. "
                        + FILL + ": caveats of these finds, and what was left out]",
                credit=FILL + ": who posted any of these first, from the known-objects check]", ai=AI)


def main(a):
    if a.what == "make":
        if a.season:
            rows = season_rows(a.season, a.ids.split(","))
            sections = {s: os.path.join(a.season, s) for s in rows.section}
            about = season_about(rows, str(rows.section.iloc[0]).split("_")[0])
        else:
            rows = pd.read_csv(a.table)
            sections = {s: os.path.join(a.sections, s) for s in rows.section}
            about = json.load(open(a.about, encoding="utf8")) if a.about else season_about(rows, str(rows.section.iloc[0]).split("_")[0])
        out = make(rows, sections, a.to, about, a.code.split(",") if a.code else (), with_code=not a.no_code)
    elif a.what == "known":
        rows = pd.read_csv(os.path.join(a.to, "candidates.csv"))
        known(rows, a.to, json.load(open(os.path.join(a.to, "about.json"), encoding="utf8"))["words"])
        sums(a.to)
        out = check(a.to)
    else:
        if a.what == "sums":
            sums(a.to)
        out = check(a.to)
    for x in out:
        print("-", x)


def add_to(sub):
    s = sub.add_parser("share", help="prepare finds for publishing: writes a folder, never sends anything")
    s.add_argument("what", choices=["make", "known", "check", "sums"])
    s.add_argument("--to", required=True, help="the folder to write or check")
    s.add_argument("--season", help="folder of the season")
    s.add_argument("--ids", default="", help="names on the newest weekly list, such as R00012, with commas")
    s.add_argument("--table", help="any table of finds")
    s.add_argument("--sections", help="folder that holds the measured sections of --table")
    s.add_argument("--about", help="file with the words for the pages")
    s.add_argument("--no-code", action="store_true", help="leave the programs out")
    s.add_argument("--code", default="", help="other scripts that were used, with commas")
