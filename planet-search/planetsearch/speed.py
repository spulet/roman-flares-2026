"""Can this computer keep up with the season? Times the two things that decide it, the internet connection and the disk, in about a minute.
The images it reads are real ones from the public archive and are not kept."""
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import archive, machine

PIECE = 8 << 20
IMAGE_MB, DAY_IMAGES, SECTIONS = 105, 120, 108      # one image of one detector; images of one field in a day; fields times detectors
RECORDS_GB, SCRATCH_GB = 9, 9        # one section over the season; one search while it runs


def connection(program, seconds=30, hands=16):
    """MB per second when reading many images at once, as the daily work does"""
    keys = []
    for p in archive.listing(f"roman/public/{program}/L2/", limit=4000):
        if p[0].endswith("_cal.asdf") and p[1] > 5e7:
            keys.append(p)
    if not keys:
        raise SystemExit(f"no images found for program {program}")
    jobs = ((k, a) for k, s in keys for a in range(0, s - PIECE, PIECE))
    end, got, lock = time.time() + seconds, [], threading.Lock()

    def work(_):
        while time.time() < end:
            with lock:
                k, a = next(jobs, (None, 0))
            if k is None:
                return
            archive.read_range(k, a, a + PIECE - 1)
            got.append(time.time())
    t = time.time()
    with ThreadPoolExecutor(hands) as ex:
        list(ex.map(work, range(hands)))
    return len(got) * PIECE / 1e6 / (time.time() - t)


def disk(folder, gb=2):
    """MB per second written. The size is small, so a slow hard disk with a fast cache can look better than it is."""
    os.makedirs(folder, exist_ok=True)
    f, b = os.path.join(folder, "speed-test.tmp"), np.random.default_rng(0).bytes(64 << 20)
    try:
        t = time.time()
        with open(f, "wb") as w:
            for _ in range(gb * 16):
                w.write(b)
            w.flush()
            os.fsync(w.fileno())
        return gb * 1024 * 1.048576 / (time.time() - t)
    finally:
        if os.path.exists(f):
            os.remove(f)


def forecast(mb_s, free_gb, sections=SECTIONS):
    day_gb = sections * DAY_IMAGES * IMAGE_MB / 1000
    return dict(day_gb=day_gb, hours=day_gb * 1000 / mb_s / 3600, month_tb=day_gb * 30.4 / 1000, need_gb=sections * RECORDS_GB + 2 * SCRATCH_GB, free_gb=free_gb)


def run(folder, program, say=print):
    os.makedirs(folder, exist_ok=True)
    w, net, free, mem = disk(folder), connection(program), shutil.disk_usage(folder).free / 1e9, machine.memory_gb()
    say(f"internet: {net:.0f} MB a second ({net * 8:.0f} Mbps) from the archive")
    say(f"disk: {w:.0f} MB a second written, {free:,.0f} GB free in {folder}")
    say(f"memory: {mem:.0f} GB, {machine.memory_gb(free=True):.0f} GB free now. One search needs up to 14 GB free")
    for n, what in ((SECTIONS, "everything (108 sections)"), (54, "half"), (18, "one field")):
        f = forecast(net, free, n)
        say(f"{what}: {f['hours']:.1f} hours of downloading for each day of data, {f['month_tb']:.0f} TB a month, {f['need_gb']:,.0f} GB of disk" + ("" if f["need_gb"] < free else " (NOT ENOUGH FREE HERE)"))
    return net, w
