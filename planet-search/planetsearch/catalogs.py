"""Known stars around a section, from VizieR: Gaia (also used to check the sky positions measured here) and lists of variable stars.
When VizieR is down, the variable stars come from their own keeper, the AAVSO, and Gaia from its own archive."""
import io
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .files import whole

MIRRORS = ["https://vizier.cds.unistra.fr/viz-bin/asu-tsv", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"]
LISTS = {
    "gaia": ("I/355/gaiadr3", "RA_ICRS,DE_ICRS,Gmag,pmRA,pmDE,VarFlag"),
    "vsx": ("B/vsx/vsx", "RAJ2000,DEJ2000,Name,Type,Period"),
}


def _query(source, columns, ra, dec, arcmin):
    q = {"-source": source, "-c": f"{ra:.5f} {dec:+.5f}", "-c.rm": f"{arcmin:.2f}", "-out": columns, "-out.max": "400000"}
    err = None
    for m in MIRRORS:
        try:
            with urllib.request.urlopen(m + "?" + urllib.parse.urlencode(q), timeout=150) as r:
                t = r.read().decode("utf8", "replace")
            if "#INFO" not in t and "VizieR" not in t:
                raise IOError("unexpected answer")
            if "QUERY_STATUS=ERROR" in t or "#INFO\tError=" in t:     # an outage, which would otherwise look like an empty sky
                raise IOError("the server reported an error")
            L = [x for x in t.splitlines() if x and not x.startswith("#")]
            i = next((k for k, x in enumerate(L) if x.startswith("---")), None)
            head = columns.split(",")
            if i is None:
                return pd.DataFrame(columns=head)
            names = L[i - 2].split("\t")
            return pd.DataFrame([x.split("\t") for x in L[i + 1:] if x.count("\t") == len(names) - 1], columns=names)
        except Exception as e:
            err = e
    raise IOError(f"VizieR could not be reached ({err})")


def _vsx_direct(ra, dec, arcmin):
    """The list of variable stars from its keeper, the AAVSO."""
    q = dict(view="api.list", ra=f"{ra:.5f}", dec=f"{dec:.5f}", radius=f"{arcmin / 60:.4f}", format="json")
    with urllib.request.urlopen("https://vsx.aavso.org/index.php?" + urllib.parse.urlencode(q), timeout=150) as r:
        t = json.loads(r.read().decode("utf8", "replace"))
    if "VSXObjects" not in t:
        raise IOError("unexpected answer from the AAVSO")
    t = (t["VSXObjects"] or {}).get("VSXObject", []) if isinstance(t["VSXObjects"], dict) else []
    t = [t] if isinstance(t, dict) else t
    return pd.DataFrame([{"RAJ2000": x.get("RA2000"), "DEJ2000": x.get("Declination2000"), "Name": x.get("Name", ""), "Type": x.get("VariabilityType", ""), "Period": x.get("Period", "")} for x in t],
                        columns=LISTS["vsx"][1].split(","))


def _gaia_direct(ra, dec, arcmin):
    """Gaia stars from the mission's own archive."""
    q = ("SELECT ra AS RA_ICRS, dec AS DE_ICRS, phot_g_mean_mag AS Gmag, pmra AS pmRA, pmdec AS pmDE, phot_variable_flag AS VarFlag FROM gaiadr3.gaia_source "
         f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.5f}, {dec:.5f}, {arcmin / 60:.4f}))")
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC="3000000", QUERY=q)).encode()
    with urllib.request.urlopen("https://gea.esac.esa.int/tap-server/tap/sync", data=data, timeout=300) as r:
        t = pd.read_csv(io.BytesIO(r.read()))
    names = {c.lower(): c for c in LISTS["gaia"][1].split(",")}
    t = t.rename(columns={c: names.get(c.lower(), c) for c in t})
    if "RA_ICRS" not in t:
        raise IOError("unexpected answer from the Gaia archive")
    if len(t) and len(t) % 1000 == 0:       # the archive cuts long answers off at a round number
        raise IOError(f"the Gaia archive sent only the first {len(t)} stars")
    return t[LISTS["gaia"][1].split(",")]


DIRECT = dict(vsx=_vsx_direct, gaia=_gaia_direct)


def _known(name, ra, dec, arcmin):
    try:
        return _query(*LISTS[name], ra, dec, arcmin)
    except IOError as first:
        try:
            return DIRECT[name](ra, dec, arcmin)
        except Exception as x:
            raise IOError(f"{first}; its own archive did not answer either ({x})".replace("\n", " "))


def nearby(section, ra, dec, year=2026.75):
    """All known stars and variables on this section. Kept on disk after the first call."""
    out = {}
    arcmin = np.hypot(np.ptp(ra) * np.cos(np.radians(np.median(dec))), np.ptp(dec)) * 30 + .1
    for name in LISTS:
        f = section.path(f"known_{name}.csv")
        if not os.path.exists(f):
            try:
                t = _known(name, (ra.min() + ra.max()) / 2, (dec.min() + dec.max()) / 2, arcmin)
                with whole(f) as part:
                    t.to_csv(part, index=False)
            except IOError as e:
                out[name] = str(e)
                continue
        t = pd.read_csv(f)
        a, d = t.columns[:2]
        t["ra"], t["dec"] = pd.to_numeric(t[a], errors="coerce"), pd.to_numeric(t[d], errors="coerce")
        if name == "gaia" and len(t):
            pm = t[["pmRA", "pmDE"]].apply(pd.to_numeric, errors="coerce").fillna(0)
            t["ra"] += pm.pmRA * (year - 2016) / 3.6e6 / np.cos(np.radians(t.dec))
            t["dec"] += pm.pmDE * (year - 2016) / 3.6e6
        out[name] = t.dropna(subset=["ra", "dec"]).reset_index(drop=True)
    return out


def flat(ra, dec, ra0, dec0):
    return np.c_[(np.asarray(ra) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec) - dec0] * 3600


def position_error(ra, dec, mag, gaia):
    """How far the positions measured here sit from Gaia's, in arcseconds (east, north), and how many stars agree."""
    ra0, dec0 = np.median(ra), np.median(dec)
    b = mag < np.nanquantile(mag, .3)
    X = flat(np.asarray(ra)[b], np.asarray(dec)[b], ra0, dec0)
    q = flat(gaia.ra, gaia.dec, ra0, dec0)
    V = [X[j] - q[i] for i, j in enumerate(cKDTree(X).query_ball_point(q, 1.2)) if j]
    if len(V) < 50:
        return np.nan, np.nan, 0
    V = np.concatenate(V)
    h, ex, ey = np.histogram2d(*V.T, bins=np.arange(-1.2, 1.21, .05))
    k = np.unravel_index(h.argmax(), h.shape)
    c = np.array([ex[k[0]] + .025, ey[k[1]] + .025])
    w = np.hypot(*(V - c).T) < .08
    return (*np.median(V[w], 0), int(w.sum()))


def label(c, known, ra0, dec0, reach=1.0):
    """Name any known variable within `reach` arcseconds of each candidate."""
    c = c.copy()
    c["known_as"], c["catalogs"] = "", "checked"
    if not len(c):
        return c
    X = flat(c.ra, c.dec, ra0, dec0)
    for name in LISTS:
        t = known.get(name)
        if isinstance(t, str):
            c["catalogs"] = "not checked: " + t
            continue
        if name == "gaia":
            t = t[t.VarFlag.astype(str).str.strip() == "VARIABLE"].reset_index(drop=True) if len(t) else t
        if t is None or not len(t):
            continue
        d, i = cKDTree(flat(t.ra, t.dec, ra0, dec0)).query(X)
        for k in np.where(d < reach)[0]:
            r = t.iloc[i[k]]
            c.iloc[k, c.columns.get_loc("known_as")] += ("; " if c.known_as.iloc[k] else "") + (
                f"{str(r.Name).strip()} ({str(r.Type).strip()}, {str(r.Period).strip()} d)" if name == "vsx" else "Gaia variable") + f' {d[k]:.2f}" away'
    return c
