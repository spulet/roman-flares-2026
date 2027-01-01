"""Which stars sat on a marked pixel (hot, warm, dead, "do not use" and so on) in which image.

The marks come from the quality flags in the archive's image files: any flag except overexposed, which is saved with the light, and cosmic ray,
whose light is put back. A star counts as marked when one of the 3 by 3 pixels at its center is. New images get their marks while they are measured.
For sections measured before December 31, 2026, this reads only the flags of each image:

usage: python -m planetsearch.marks --folder SECTION"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import archive
from .archive import JUMP, SATURATED, SIZE as N
from .files import whole

FOLDER = "marks"


def under(bad, p):
    """True for stars at pixel positions p with a marked pixel among the 3 by 3 around them."""
    out = np.zeros(len(p), bool)
    ok = np.where(np.isfinite(p).all(1) & (p.min(1) > 5) & (p.max(1) < N - 6))[0]
    x, y = np.round(p[ok]).astype(int).T
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            out[ok] |= bad[y + i, x + j]
    return out


def save(section, batch, marked, exposure):
    """marked: [star, image]. One small file beside each file of measured light, with the same name."""
    os.makedirs(section.path(FOLDER), exist_ok=True)
    with whole(section.path(FOLDER, batch)) as part:
        np.savez_compressed(part, marked=np.packbits(marked, 1), exposure=np.asarray(exposure).astype("U"))


def missing(section):
    return [b for b in section.frames().batch.unique() if not os.path.exists(section.path(FOLDER, b))]


def fill(section, threads=6, say=print):
    """Read the flags of images that were measured without saving marks."""
    from .measure import poly
    todo = missing(section)
    if not todo:
        return
    B = poly(*np.load(section.path("stars.npz"))["X"].T)
    for b in todo:
        z = np.load(section.path("light", b))
        names, maps = z["exposure"], z["map"]

        def one(k):
            if not np.isfinite(maps[k]).all():          # never lined up: no light was measured either
                return np.zeros(len(B), bool)
            key = section.keys(str(names[k]))[0]
            q = archive._array(key, archive.image_blocks(key)["dq"])
            return under((q & ~np.uint32(SATURATED | JUMP)) > 0, B @ maps[k])
        with ThreadPoolExecutor(threads) as ex:
            save(section, b, np.stack(list(ex.map(one, range(len(names)))), 1), names)
        say(f"  marks read for {b}")


class Marks:
    """Marked or overexposed, for any stars, in the order of `frames` (rows of section.frames(), any order or part). Kept packed: about 130 MB for a season."""

    def __init__(self, section, frames, star):
        self.n, self.part = len(frames), []
        for b, g in frames.reset_index(drop=True).groupby("batch", sort=False):
            z, light = np.load(section.path(FOLDER, b)), np.load(section.path("light", b))
            if not (z["exposure"][g.col.values] == g.exposure.values.astype("U")).all():
                raise ValueError(f"{b}: the marks belong to other images")
            self.part.append((z["marked"][star] | light["sat"][star], len(z["exposure"]), g.index.values, g.col.values))

    def rows(self, i):
        out = np.zeros((len(i), self.n), bool)
        for m, n, here, col in self.part:
            out[:, here] = np.unpackbits(m[i], 1, count=n)[:, col] > 0
        return out


if __name__ == "__main__":
    from .measure import Section
    a = argparse.ArgumentParser()
    a.add_argument("--folder", required=True)
    fill(Section(a.parse_args().folder), say=lambda *x: print(*x, flush=True))
