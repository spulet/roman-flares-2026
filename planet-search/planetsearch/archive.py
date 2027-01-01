"""Find and read Roman files in the public archive bucket. No account is needed."""
import http.client
import io
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = "https://stpubdata.s3.us-east-1.amazonaws.com/"
ROOT = "roman/public/"
NAME = re.compile(r"(r(\d{5})(\d{2})(\d{3})(\d{3})(\d{3})(\d{3})_(\d+))_(wfi\d\d)_(\w+?)_(cat\.parquet|cal\.asdf)$")
SIZE = 4088                 # pixels along one side of a detector image
SATURATED, JUMP = 2, 4      # bits in the image's quality flags


class Missing(Exception):
    """The archive has no such file."""


FRESH = 5                   # seconds an unused connection is trusted; the archive closes idle ones
_IDLE, _LOCK = {}, threading.Lock()         # connections kept open between requests, because setting up a new one costs several round trips


def _forget():
    """A helper started by copying this program (Linux) must not share its connections."""
    global _IDLE, _LOCK
    _IDLE, _LOCK = {}, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)


def _connect(u):
    kind = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    proxy = urllib.request.getproxies().get(u.scheme)
    if not proxy or urllib.request.proxy_bypass(u.hostname):
        return kind(u.netloc, timeout=120)
    p = urllib.parse.urlsplit(proxy if "//" in proxy else "//" + proxy)
    c = kind(p.hostname, p.port or 80, timeout=120)
    c.set_tunnel(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    return c


def _ask(url, headers=None, method=None):
    """One request, over a connection that is already open if there is one."""
    u = urllib.parse.urlsplit(url)
    where = u.scheme, u.netloc
    while True:
        old = None
        with _LOCK:
            idle = _IDLE.setdefault(where, [])
            while idle and old is None:
                t, c = idle.pop()                   # the one used last
                if time.monotonic() - t < FRESH:
                    old = c
                else:
                    c.close()
        c = old or _connect(u)
        try:
            c.request(method or "GET", u.path + ("?" + u.query if u.query else ""), headers=headers or {})
            r = c.getresponse()
            body = r.read()
            break
        except (ConnectionError, http.client.BadStatusLine):
            c.close()
            if old is None:
                raise                               # a kept connection may simply have been closed meanwhile: try the next, then a new one
        except BaseException:
            c.close()
            raise
    if r.will_close:
        c.close()
    else:
        with _LOCK:
            _IDLE.setdefault(where, []).append((time.monotonic(), c))
    if r.status >= 300:
        raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
    return body, r.headers


def _open(url, headers=None, method=None, tries=12):
    """Keeps trying for about four minutes, so a short internet outage does not end the day's work."""
    for k in range(tries):
        try:
            return _ask(url, headers, method)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise Missing(url) from e
            if k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
        time.sleep(min(1 + 2 * k, 30))


def read_range(key, a, b):
    """Bytes a..b inclusive; a short answer counts as a failure."""
    for k in range(4):
        r, _ = _open(BASE + key, {"Range": f"bytes={a}-{b}"})
        if len(r) == b - a + 1:
            return r
        time.sleep(1 + k)
    raise IOError(f"short read from {key}")


def file_size(key):
    return int(_open(BASE + key, method="HEAD")[1]["Content-Length"])


def listing(prefix, delimiter=None, limit=None):
    """[(key, size)] under a prefix, or the sub-folders when a delimiter is given."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["continuation-token"] = token
        t = _open(BASE + "?" + urllib.parse.urlencode(q))[0].decode()
        if delimiter:
            out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", t)
        else:
            out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", t)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", t)
        if not m or (limit and len(out) >= limit):
            return out
        token = m.group(1).replace("&amp;", "&")


def programs():
    return [p.split("/")[2] for p in listing(ROOT, "/")]


# ---------- star lists (parquet) ----------

class _Sparse(io.RawIOBase):
    """Lets pyarrow read a file of which only some pieces were downloaded."""
    def __init__(self, size, pieces): self.size, self.pieces, self.p = size, pieces, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else self.size + o
        return self.p
    def read(self, n=-1):
        n = self.size - self.p if n < 0 else n
        for a, b in self.pieces:
            if a <= self.p and self.p + n <= a + len(b):
                r = b[self.p - a:self.p - a + n]
                self.p += n
                return r
        if self.p < 4 and n <= 4:
            self.p += n
            return b"PAR1"[:n]
        raise IOError("piece not downloaded")
    def readinto(self, b):
        r = self.read(len(b))
        b[:len(r)] = r
        return len(r)


def _footer(key, size):
    a = max(0, size - 70000)
    t = read_range(key, a, size - 1)
    n = struct.unpack("<I", t[-8:-4])[0]
    if n + 8 > len(t):
        a = size - n - 8
        t = read_range(key, a, size - 1)
    return pq.read_metadata(io.BytesIO(b"PAR1" + t[-8 - n:])), a, t


def list_header(key, size=None):
    """When and where an exposure was taken, read from the end of its star list."""
    m, _, _ = _footer(key, size or file_size(key))
    g = lambda k: (m.metadata or {}).get(("roman.meta." + k).encode(), b"").decode()
    f = lambda k: float(g(k)) if g(k) not in ("", "None") else np.nan
    return dict(start=g("exposure.start_time"), seconds=f("exposure.effective_exposure_time"), ra=f("wcsinfo.ra_ref"),
                dec=f("wcsinfo.dec_ref"), angle=f("pointing.pa_aperture"), problem=g("exposure.data_problem"), sources=m.num_rows)


LIST_COLUMNS = ["x_psf", "y_psf", "ra_psf", "dec_psf", "psf_flux", "aper02_flux"]


def read_list(key, size=None, want=LIST_COLUMNS):
    size = size or file_size(key)
    m, a0, tail = _footer(key, size)
    idx = {m.schema.column(i).name: i for i in range(m.num_columns)}
    lost = [w for w in want if w not in idx]
    if lost:
        raise KeyError(f"star list has no column {lost}; the archive's format may have changed")
    spans = []
    for g in range(m.num_row_groups):
        for w in want:
            c = m.row_group(g).column(idx[w])
            a = min(x for x in (c.dictionary_page_offset, c.data_page_offset) if x)
            spans.append([a, a + c.total_compressed_size])
    spans.sort()
    join = [spans[0]]
    for a, b in spans[1:]:
        if a - join[-1][1] < 300000:
            join[-1][1] = max(b, join[-1][1])
        else:
            join.append([a, b])
    t = pq.ParquetFile(_Sparse(size, [(a, read_range(key, a, b - 1)) for a, b in join] + [(a0, tail)])).read(columns=want)
    d = {w: t[w].to_numpy().astype("f8") for w in want}
    ok = np.isfinite(d["x_psf"] + d["y_psf"] + d["ra_psf"] + d["dec_psf"]) & (d["psf_flux"] > 0)
    return {k: v[ok] for k, v in d.items()}


# ---------- images (ASDF) ----------

_DTYPE = {"float32": "<f4", "uint32": "<u4", "float16": "<f2"}


def _decompress(raw, kind, size):
    import lz4.block
    if kind == b"\0\0\0\0":
        return raw
    if kind == b"lz4\0":
        out, o = [], 0
        while o < len(raw):
            n = struct.unpack(">I", raw[o:o + 4])[0]
            u = struct.unpack("<I", raw[o + 4:o + 8])[0]
            out.append(lz4.block.decompress(raw[o + 8:o + 4 + n], uncompressed_size=u))
            o += 4 + n
        return b"".join(out)
    if kind == b"zlib":
        import zlib
        return zlib.decompress(raw)
    if kind == b"bzp2":
        import bz2
        return bz2.decompress(raw)
    raise ValueError(f"unknown image compression {kind}")


def image_blocks(key, size=None):
    """Where the needed arrays sit in an image file: {name: (offset, numpy type, shape)}. Read from the file, never assumed."""
    size = size or file_size(key)
    head = b""
    while b"\n...\n" not in head and len(head) < min(size, 6_000_000):
        head += read_range(key, len(head), min(size, len(head) + 400000) - 1)
    text = head[:head.find(b"\n...")].decode("utf8", "replace")
    tail = read_range(key, size - 8000, size - 1)
    i = tail.rfind(b"#ASDF BLOCK INDEX")
    if i < 0:
        raise ValueError("image file has no block index; the archive's format may have changed")
    off = [int(x) for x in re.findall(r"- (\d+)", tail[i:].decode())]
    out = {}
    for name in ("data", "dq", "dumo"):
        m = re.search(r"\n  %s: !core/ndarray[^\n]*((?:\n   +[^\n]*)+)" % name, text)
        if m:
            f = dict(re.findall(r"(\w+): ([^\n]+)", m[1]))
            out[name] = (off[int(f["source"])], _DTYPE[f["datatype"].strip()], tuple(int(x) for x in re.findall(r"\d+", f["shape"])))
    if "data" not in out or "dq" not in out:
        raise ValueError("image file lacks its picture or its quality flags")
    return out


def _array(key, spec, pos=None):
    """One whole array. pos: an empty list to fill with where its compressed pieces start, or with nothing if they cannot be read apart."""
    a, dt, shape = spec
    h = read_range(key, a, a + 63)
    if h[:4] != b"\xd3BLK":
        raise ValueError("bad block in image file")
    hs = struct.unpack(">H", h[4:6])[0]
    _, kind, _, used, _ = struct.unpack(">I4sQQQ", h[6:38])
    a += 6 + hs
    cuts = np.linspace(0, used, 5).astype(int)
    with ThreadPoolExecutor(4) as ex:
        raw = b"".join(ex.map(lambda c: read_range(key, a + int(c[0]), a + int(c[1]) - 1), zip(cuts[:-1], cuts[1:])))
    if pos is not None and kind == b"lz4\0":
        o, first = 0, a
        while o < len(raw):
            pos.append(first + o)
            o += 4 + struct.unpack(">I", raw[o:o + 4])[0]
        pos.append(first + o)
        if len(pos) != -(-shape[0] * shape[1] * np.dtype(dt).itemsize // CHUNK) + 1:      # not the piece size that strips rely on
            pos.clear()
    return np.frombuffer(_decompress(raw, kind, used), dt).reshape(shape)


def read_image(key, layout=None):
    """One detector image ready to measure, plus maps of overexposed and otherwise flagged pixels.

    Pixels flagged for a cosmic ray keep the light the archive set aside ("dumo"). In crowded fields that
    light is mostly real starlight: leaving it out triples the scatter of stars that are not overexposed.
    layout: an empty dict to fill with what `strip_index` would say, for reading strips later without looking it up."""
    size = file_size(key)
    b = image_blocks(key, size)
    pos = {k: [] for k in b}
    with ThreadPoolExecutor(3) as ex:
        r = dict(zip(b, ex.map(lambda k: _array(key, b[k], pos[k]), b)))
    if layout is not None and all(pos.values()):
        layout.update(size=size, parts={k: (b[k], pos[k]) for k in b})
    d, q = r["data"].astype("f4"), r["dq"]
    if "dumo" in r:
        m = ((q & JUMP) > 0) & ((q & SATURATED) == 0)
        d[m] += np.nan_to_num(r["dumo"].astype("f4"))[m]
    d -= np.float32(np.nanpercentile(d[::4, ::4], 20))
    d[~np.isfinite(d)] = 0
    return d, (q & SATURATED) > 0, (q & ~np.uint32(SATURATED | JUMP)) > 0


# ---------- which exposures belong together ----------

def exposures(program, filt="f146", detector="wfi01", threads=24, known=None):
    """Every exposure of a program in one filter: name, time and pointing. One detector stands for all 18.

    `known` is an earlier answer; only exposures missing from it are looked up."""
    pre = f"{ROOT}{program}/L4/r{int(program):05d}"
    with ThreadPoolExecutor(threads) as ex:
        keys = sum(ex.map(lambda i: listing(f"{pre}{i:02d}"), range(100)), [])
    rows = []
    for k, s in keys:
        m = NAME.search(k)
        if m and m[9] == detector and m[10] == filt and m[11] == "cat.parquet":
            rows.append(dict(exposure=m[1], plan=m[3], key=k, size=s))
    e = pd.DataFrame(rows)
    if known is not None and len(known) and len(e):
        e = e[~e.exposure.isin(known.exposure)].reset_index(drop=True)
        if not len(e):
            return known.copy()
    if not len(e):
        return e
    with ThreadPoolExecutor(threads) as ex:
        h = list(ex.map(lambda r: list_header(*r), zip(e.key, e["size"])))
    e = pd.concat([e, pd.DataFrame(h)], axis=1)
    e["time"] = pd.to_datetime(e.start, format="ISO8601", errors="coerce")
    e = e.dropna(subset=["time", "ra", "dec"])
    if known is not None and len(known):
        e = pd.concat([known[[c for c in known if c in e]], e], ignore_index=True)
    e = e.sort_values("time").reset_index(drop=True)
    e["hours"] = (e.time - e.time.min()).dt.total_seconds() / 3600
    return e.drop(columns=["key", "size", "start"], errors="ignore")


def group_fields(e, reach=60.0, seen=None):
    """Number the pointings: exposures within `reach` arcsec and 5 degrees of rotation are one field.

    `seen` is a list of (ra, dec, angle) whose numbers must not change; new pointings are added to it."""
    e = e.copy()
    field, seen = [], [] if seen is None else seen
    for r in e.itertuples():
        for i, (ra, dec, pa) in enumerate(seen):
            turn = abs((r.angle - pa + 180) % 360 - 180) if np.isfinite(r.angle + pa) else 0
            if np.hypot((r.ra - ra) * np.cos(np.radians(dec)), r.dec - dec) * 3600 < reach and turn < 5:
                field.append(i + 1)
                break
        else:
            seen.append((r.ra, r.dec, r.angle))
            field.append(len(seen))
    e["field"] = field
    return e


def keys_for(program, exposure, detector, filt="f146"):
    return (f"{ROOT}{program}/L2/{exposure}_{detector}_{filt}_cal.asdf", f"{ROOT}{program}/L4/{exposure}_{detector}_{filt}_cat.parquet")


# ---------- a narrow strip of an image, without downloading the rest ----------

CHUNK = 4194304             # the archive compresses images in pieces of this size


def strip_index(key):
    """Where every compressed piece of an image's arrays starts, so that strips can be read directly."""
    b = image_blocks(key)

    def one(spec):
        a, dt, shape = spec
        h = read_range(key, a, a + 63)
        if h[10:14] != b"lz4\0":            # other packing: strips are cut from the whole array
            return None
        total = shape[0] * shape[1] * np.dtype(dt).itemsize
        pos = [a + 6 + struct.unpack(">H", h[4:6])[0]]
        for _ in range(-(-total // CHUNK)):
            pos.append(pos[-1] + 4 + struct.unpack(">I", read_range(key, pos[-1], pos[-1] + 3))[0])
        return pos
    with ThreadPoolExecutor(3) as ex:
        return {k: (b[k], p) for k, p in zip(b, ex.map(one, b.values()))}


def _strip_rows(key, spec, pos, y0, y1):
    import lz4.block
    if pos is None:
        return _array(key, spec)[y0:y1]
    _, dt, shape = spec
    wide = shape[1] * np.dtype(dt).itemsize
    b0, b1, total, out = y0 * wide, y1 * wide, shape[0] * wide, []
    for i in range(b0 // CHUNK, (b1 - 1) // CHUNK + 1):
        u = min(CHUNK, total - i * CHUNK)
        lo, hi, start, end = max(b0 - i * CHUNK, 0), min(b1 - i * CHUNK, u), pos[i], pos[i + 1]
        if end - start - 8 == u + 2 + (u - 15) // 255:      # stored without compression: read only the bytes needed
            out.append(read_range(key, end - u + lo, end - u + hi - 1))
        else:
            out.append(lz4.block.decompress(read_range(key, start + 8, end - 1), uncompressed_size=u)[lo:hi])
    return np.frombuffer(b"".join(out), dt).reshape(y1 - y0, shape[1])


def read_strip(key, y0, y1, index=None):
    """Rows y0..y1 of an image, corrected like read_image, with overexposed and other bad pixels marked."""
    index = index or strip_index(key)
    with ThreadPoolExecutor(3) as ex:
        r = dict(zip(index, ex.map(lambda k: _strip_rows(key, *index[k], y0, y1), index)))
    d, q = r["data"].astype("f4"), r["dq"]
    if "dumo" in r:
        m = ((q & JUMP) > 0) & ((q & SATURATED) == 0)
        d[m] += np.nan_to_num(r["dumo"].astype("f4"))[m]
    return d, (q & SATURATED) > 0, (q & ~np.uint32(SATURATED | JUMP)) > 0
