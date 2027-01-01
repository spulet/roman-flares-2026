"""Keeps the pieces of images that the dip check will need again, so that nothing is downloaded twice.

Two things are kept in each section's `kept` folder:
  - where the parts of each image file sit (a few hundred bytes per image, noted while the image is measured)
  - the strips of image around every find (12 to 28 MB for a find). Next week's search checks most of the same finds again

Strips are stored exactly as they were read, so a check gives the same answer with or without them. The strips of
a star that is no longer a find are removed after the check. The folder can be deleted at any time: it is only a saving."""
import json
import os
import shutil

import numpy as np

from . import archive
from .files import whole

MOST_GB = 4.5               # strips kept for one section; the strongest finds come first. 108 sections then need at most 490 GB
FREE_GB = 250               # nothing is kept when the disk has less room than this


def note(folder, name, index):
    """Save file layouts as one small table."""
    if index:
        os.makedirs(folder, exist_ok=True)
        with whole(os.path.join(folder, f"index-{name}.json")) as part, open(part, "w") as f:
            json.dump(index, f)


class Kept:
    def __init__(self, section, most_gb=MOST_GB, free_gb=FREE_GB):
        self.dir, self.most, self.free = section.path("kept"), most_gb * 1e9, free_gb * 1e9
        os.makedirs(self.dir, exist_ok=True)
        self.index, self.new, self.used, self.bytes = {}, {}, set(), 0
        for n in sorted(os.listdir(self.dir)):
            if n.startswith("index-") and n.endswith(".json"):
                try:
                    self.index.update(json.load(open(os.path.join(self.dir, n))))
                except ValueError:
                    pass

    def where(self, key):
        """The parts of one image file. A file that changed its size since was replaced, and is looked up again."""
        name = os.path.basename(key)
        k = self.index.get(name)
        if k and archive.file_size(key) == k["size"]:
            return {a: ((b[0], b[1], tuple(b[2])), p) for a, (b, p) in k["parts"].items()}
        parts = archive.strip_index(key)
        self.new[name] = self.index[name] = dict(size=archive.file_size(key), parts=parts)
        return parts

    def file(self, x): return os.path.join(self.dir, f"star-{x[0]:.2f}-{x[1]:.2f}.npz")

    def strips(self, x):
        """{(exposure, first row): strip} kept for the star at this place on the detector."""
        try:
            with np.load(self.file(x)) as z:
                d, s, b, wide = z["d"], z["s"], z["b"], z["d"].shape[2]
                s, b = (np.unpackbits(q, axis=2, count=wide).astype(bool) for q in (s, b))
                return {(str(e), int(y)): (int(y), d[i], s[i], b[i]) for i, (e, y) in enumerate(zip(z["exposure"], z["row"]))}
        except FileNotFoundError:
            return {}
        except Exception:           # a damaged file is only a lost saving
            return {}

    def keep(self, x, had, got):
        """Store the strips one star was checked with. had: what was kept before, got: what was used now."""
        f = self.file(x)
        if os.path.basename(f) in self.used:            # one star can be on the list twice
            had = self.strips(x)
            got = {**had, **got}
        size = sum(d.nbytes * 1.07 for _, d, _, _ in got.values())
        if not got or self.bytes + size > self.most:
            return
        same = set(got) == set(had)
        if not same and shutil.disk_usage(self.dir).free - size < self.free:
            return
        self.used.add(os.path.basename(f))
        self.bytes += size
        if same:
            return
        k = sorted(got)
        with whole(f) as part:
            np.savez(part, exposure=np.array([a for a, _ in k]), row=np.array([y for _, y in k]), d=np.stack([got[a][1] for a in k]),
                     s=np.packbits(np.stack([got[a][2] for a in k]), axis=2), b=np.packbits(np.stack([got[a][3] for a in k]), axis=2))

    def finish(self):
        """Save what was looked up, and remove the strips of stars that are no longer finds."""
        if self.new:
            old = os.path.join(self.dir, "index-checks.json")
            try:
                self.new = {**json.load(open(old)), **self.new}
            except (FileNotFoundError, ValueError):
                pass
            note(self.dir, "checks", self.new)
        for n in os.listdir(self.dir):
            if n.startswith("star-") and n not in self.used:
                os.remove(os.path.join(self.dir, n))
