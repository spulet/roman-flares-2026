"""One day's work on a rented computer: measure the new images, search everything once a week, keep to the spending limit,
and hand back small result tables. `server/boot.sh` calls this each time the computer wakes up, and then switches it off.

After the planet work, with what is left of the day and of the money, it looks for asteroids in the same images.

Everything it needs to know is in one settings file (see `server/season.sh`). Without a bucket in the settings it runs
on any computer and talks to nobody but the image archive."""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile

import numpy as np
import pandas as pd

from . import archive, machine, report
from .files import whole
from .measure import Section

DISK_MONTH = .08            # dollars per GB each month
ADDRESS_HOUR = .005         # dollars per hour for the internet address while the computer is on
KEEP_DAYS = 30              # the spending limit always holds back this many days of disk, so nothing is lost when work stops
CHUNK = 240                 # images measured in one section before moving to the next
SCRATCH_GB = 12             # disk one search needs while it runs
SEARCH_GB = 12              # memory allowed for one search
PREPARE_GB = 16             # must be free before a second search starts on your own computer; its first minutes use up to 14 GB
ASTEROID_GB = 3.9           # memory allowed for one section's asteroid work
DEFAULTS = dict(out="/data/results", program="auto", fields="auto", detectors="all", filter="f146", first_day="2027-02-01", last_day="2027-05-15",
                limit_dollars=400., hourly_dollars=.81, max_hours=14., search_every_days=7., first_search_after_days=3., min_images=40, max_disk_gb=1200, asteroid_dollars=0.,
                bucket="", review="", region="us-east-1", start_schedule="", volume="", until="", center=[262, 272, -34, -24], local=False, cores=0, searches_at_once=0, scratch="")


def now(): return dt.datetime.now(dt.timezone.utc)


def _write(path, x):
    with whole(path) as part, open(part, "w") as f:
        json.dump(x, f, indent=1, default=str)


def _read(path, other):
    try:
        return json.load(open(path))
    except (FileNotFoundError, ValueError):
        return other


def _uptime():
    try:
        return float(open("/proc/uptime").read().split()[0]) / 3600
    except OSError:
        return 0.


def _short_of_memory(code, log):
    """Linux kills a program that runs out of memory (a negative code); on Windows it stops with an error message."""
    return code < 0 or any(x in open(log, errors="replace").read() for x in ("MemoryError", "Unable to allocate", "paging file"))


def _boot():
    try:
        return open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError:
        return "this computer"


# ---------- money ----------

class Ledger:
    """What the server has cost so far, worked out from its own hours and disk. Amazon's bill is a day or so behind; this is not."""

    def __init__(self, path, plan):
        self.path, self.plan = path, plan
        self.d = _read(path, None)
        if self.d is None:
            if os.path.exists(path):        # never start counting from zero because of a damaged file
                raise RuntimeError(f"{path} cannot be read, so the money spent so far is unknown")
            self.d = dict(sessions={}, disk=[])
        self.lock = threading.Lock()

    def tick(self, disk_gb, t=None, boot=None, uptime=None):
        """Note that the computer is on now and how large its disk is."""
        t, boot = (t or now()).timestamp(), boot or _boot()
        with self.lock:
            s = self.d["sessions"].setdefault(boot, dict(start=t - (_uptime() if uptime is None else uptime) * 3600, rate=self.plan["hourly_dollars"]))
            s["end"] = max(t, s.get("end", 0))
            if not self.d["disk"] or self.d["disk"][-1][1] != disk_gb:
                self.d["disk"].append([s["start"] if not self.d["disk"] else t, disk_gb])
            _write(self.path, self.d)

    def spent(self, t=None):
        t = (t or now()).timestamp()
        on = sum(((s["end"] - s["start"]) / 3600 + .05) * (s["rate"] + ADDRESS_HOUR) for s in self.d["sessions"].values())
        k = self.d["disk"] + [[t, 0]]
        disk = sum((b[0] - a[0]) / 86400 * a[1] for a, b in zip(k[:-1], k[1:])) * DISK_MONTH / 30.4
        return on + disk

    def left(self, t=None):
        gb = self.d["disk"][-1][1] if self.d["disk"] else 0
        return self.plan["limit_dollars"] - self.spent(t) - gb * DISK_MONTH / 30.4 * KEEP_DAYS

    def hours_left(self, t=None):
        """How long the computer may stay on: until the money or this day's hours run out."""
        s = self.d["sessions"].get(_boot())
        today = self.plan["max_hours"] - ((t or now()).timestamp() - s["start"]) / 3600 if s else self.plan["max_hours"]
        return min(today, self.left(t) / (self.plan["hourly_dollars"] + ADDRESS_HOUR))


class NoCost:
    """Stands in for Ledger on your own computer, where only the hours are limited."""

    def __init__(self, path, plan):
        self.plan, self.start, self.d = plan, time.time(), dict(sessions={}, disk=[])

    def tick(self, *a, **k): pass
    def spent(self, t=None): return 0.
    def left(self, t=None): return self.plan["limit_dollars"]
    def hours_left(self, t=None): return self.plan["max_hours"] - (time.time() - self.start) / 3600


# ---------- Amazon ----------

class Cloud:
    """The four things the server may do in the account. Does nothing when the settings name no bucket."""

    def __init__(self, plan):
        self.plan, self.on = plan, bool(plan["bucket"])
        if self.on:
            import boto3
            self.make = lambda n: boto3.client(n, region_name=plan["region"])

    def put(self, path, name):
        if self.on:
            kind = "application/json" if name.endswith(".json") else "application/zip" if name.endswith(".zip") else "text/plain; charset=utf-8"
            self.make("s3").upload_file(path, self.plan["bucket"], f"{self.plan['review']}/{name}", ExtraArgs=dict(ContentType=kind, CacheControl="no-store"))

    def grow(self, gb):
        """Enlarge the disk. Amazon allows this once every six hours and never lets a disk shrink."""
        if not (self.on and self.plan["volume"]):
            return False
        c, out = self.make("ec2"), self.plan["out"]
        dev = subprocess.run(["findmnt", "-no", "SOURCE", "--target", out], capture_output=True, text=True).stdout.strip()

        def stretch():
            r = subprocess.run(["resize2fs", dev], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError((r.stderr.strip().split("\n") or [""])[-1][:200])
        stretch()               # in case an earlier enlargement was cut short
        if shutil.disk_usage(out).total / 2**30 > .95 * gb:
            return True
        c.modify_volume(VolumeId=self.plan["volume"], Size=int(gb))
        for _ in range(60):
            m = c.describe_volumes_modifications(VolumeIds=[self.plan["volume"]])["VolumesModifications"]
            if m and m[0]["ModificationState"] in ("optimizing", "completed"):
                break
            time.sleep(5)
        stretch()
        return True

    def stop_waking(self):
        if self.on and self.plan["start_schedule"]:
            try:
                self.make("scheduler").delete_schedule(Name=self.plan["start_schedule"])
            except Exception as x:
                if "ResourceNotFound" not in str(x):
                    raise


# ---------- the day ----------

class Day:
    def __init__(self, plan, say=print):
        self.plan = {**DEFAULTS, **plan}
        self.out = self.plan["out"]
        os.makedirs(os.path.join(self.out, "server"), exist_ok=True)
        self.log = open(self.f("log.txt"), "a")
        self.print = say
        self.cloud = Cloud(self.plan)
        self.money = (NoCost if self.plan["local"] else Ledger)(self.f("money.json"), self.plan)
        self.state = _read(self.f("state.json"), dict(program=None, fields=[], cycle=None, last_cycle=None, finished=0))
        self.problems, self.backlog, self.measured = [], {}, 0
        self.cores = self.plan["cores"] or os.cpu_count()
        self.t0 = now()

    def f(self, name): return os.path.join(self.out, "server", name)

    def say(self, *a):
        line = " ".join(str(x) for x in a)
        self.log.write(f"{now():%Y-%m-%d %H:%M:%S} {line}\n")
        self.log.flush()
        self.print(line, flush=True)

    def problem(self, x):
        if x not in self.problems:
            self.problems.append(x)
            self.say("PROBLEM:", x)

    def save(self): _write(self.f("state.json"), self.state)
    def disk(self): return shutil.disk_usage(self.out)
    def disk_gb(self): return round(self.disk().total / 2**30)
    def rate(self): return self.plan["hourly_dollars"] + ADDRESS_HOUR
    def tick(self): self.money.tick(self.disk_gb())
    def time_left(self): return self.money.hours_left() - .25          # the last quarter hour is for packing up

    def exposures(self):
        """All exposures so far, with field numbers that never change once given."""
        p = self.plan
        if not self.state["program"]:
            if p["program"] != "auto":
                self.state["program"] = str(p["program"])
            else:
                best = (0, None)
                for q in archive.programs():
                    e = archive.exposures(q, p["filter"])
                    e = self.wanted(e) if len(e) else e
                    if len(e) > best[0] and e.time.sort_values().diff().dt.total_seconds().median() < 1800:
                        best = (len(e), q)
                if best[0] < p["min_images"]:
                    return pd.DataFrame()
                self.state["program"] = best[1]
                self.say(f"found the survey: program {best[1]}, {best[0]} images so far")
            self.save()
        cache = self.f("exposures.pkl")
        e = archive.exposures(self.state["program"], p["filter"], known=pd.read_pickle(cache) if os.path.exists(cache) else None)
        if not len(e):
            return e
        with whole(cache) as part:
            e.to_pickle(part)
        e = self.wanted(e)
        if len(e):
            seen = [tuple(x) for x in self.state["fields"]]
            e = archive.group_fields(e, seen=seen)
            self.state["fields"] = seen
            self.save()
        return e

    def wanted(self, e):
        a, b, c, d = self.plan["center"]
        e = e[e.ra.between(a, b) & e.dec.between(c, d) & (e.time >= pd.Timestamp(self.plan["first_day"]))]
        return e[e.time < pd.Timestamp(self.plan["until"])] if self.plan["until"] else e

    def sections(self, e):
        n = e.groupby("field").size()
        fields = [int(f) for f in n.index[n >= self.plan["min_images"]]]
        if self.plan["fields"] != "auto":
            fields = [f for f in fields if f in self.plan["fields"]]
        dets = [f"wfi{i:02d}" for i in (range(1, 19) if self.plan["detectors"] == "all" else self.plan["detectors"])]
        return [(f, d) for d in dets for f in fields]

    def folder(self, f, d): return os.path.join(self.out, f"{self.state['program']}_f{f}_{d}")

    def room(self, need):
        """Make sure `need` GB are free, enlarging the disk if it may be."""
        if self.plan["scratch"]:            # working copies are on another disk: look there, and leave only the records to this one
            os.makedirs(self.plan["scratch"], exist_ok=True)
            if shutil.disk_usage(self.plan["scratch"]).free / 2**30 < need:
                return False
            need = min(need, 8)
        free = self.disk().free / 2**30
        if free >= need:
            return True
        size = self.disk_gb()
        want = min(max(size + need - free + 40, size * 1.25), self.plan["max_disk_gb"])
        try:
            if want > size + 1 and self.cloud.grow(np.ceil(want)):
                self.tick()
                self.say(f"disk enlarged from {size} to {self.disk_gb()} GB")
        except Exception as x:
            self.problem(f"the disk could not be enlarged: {x}")
        return self.disk().free / 2**30 >= need

    def measure(self, e):
        S = {}
        for f, d in self.sections(e):
            try:
                s = Section(self.folder(f, d), self.state["program"], f, d, self.plan["filter"])
                done = s.frames()
                S[f, d] = [s, e[(e.field == f) & ~e.exposure.isin(done.exposure)].sort_values("hours"), 0]
            except Exception as x:
                self.problem(f"field {f} {d} could not be opened: {x}")
        self.sizes(S)
        while True:
            k = max((k for k in S if len(S[k][1])), key=lambda k: len(S[k][1]), default=None)     # the furthest behind goes first
            if k is None:
                return
            if self.time_left() <= 0:
                self.say("out of time for today; the rest waits for tomorrow")
                return
            self.pause()
            if not self.room(8):
                self.problem("the disk is nearly full, so measuring stopped")
                return
            s, todo, failed = S[k]
            q = todo.iloc[:CHUNK]
            t, hands = time.time(), max(1, self.cores // (1 + failed))      # a second try uses half the helpers, in case memory ran out
            try:
                if not os.path.exists(s.path("stars.npz")):
                    s.build_star_list(e[e.field == k[0]], hands, self.say)
                before = len(s.frames())
                s.measure(q, hands, self.say)
                n = len(s.frames()) - before
                self.measured += n
                S[k][1] = todo.iloc[len(q):]
                self.say(f"field {k[0]} {k[1]}: {n} images measured in {time.time() - t:.0f} s, {len(S[k][1])} to go")
            except Exception as x:
                S[k][2] += 1
                self.say(traceback.format_exc())
                if S[k][2] >= 2:
                    self.problem(f"field {k[0]} {k[1]} could not be measured: {x}")
                    S[k][1] = todo.iloc[:0]
            self.sizes(S)

    def sizes(self, S):
        self.backlog = {f"field {f} {d}": len(v[1]) for (f, d), v in S.items() if len(v[1])}

    def due(self, e):
        c, last = self.state["cycle"], self.state["last_cycle"]
        if c:
            return True
        if (e.time.max() - e.time.min()).total_seconds() / 86400 < self.plan["first_search_after_days"]:
            return False
        return last is None or (now() - dt.datetime.fromisoformat(last)).total_seconds() / 86400 >= self.plan["search_every_days"] - .5

    def measured_any(self, k):
        """The section has a star list and at least one batch of measured images."""
        light = os.path.join(self.folder(*k), "light")
        return os.path.exists(os.path.join(self.folder(*k), "stars.npz")) and os.path.isdir(light) and any(x.endswith(".npz") and ".part" not in x for x in os.listdir(light))

    def prepared(self, k):
        folder = self.folder(*k)
        return os.path.join(self.plan["scratch"], os.path.basename(folder), "prepared") if self.plan["scratch"] else os.path.join(folder, "tmp", "prepared")

    def pause(self):
        """Called between pieces of work. The nightly program uses it to write its reports on time."""

    def may_start(self, run):
        """On your own computer other programs use memory too, so searches start one after another, each when there is room."""
        return not run or not self.plan["local"] or (all(os.path.exists(self.prepared(k)) for k in run) and machine.memory_gb(free=True) > PREPARE_GB)

    def search(self, e):
        """Search every section. What does not fit into today goes on tomorrow."""
        if not self.due(e):
            return
        st = self.state
        if not st["cycle"]:
            st["cycle"] = dict(started=now().isoformat(), done=[], tries={}, failed=[], took=[])
        c = st["cycle"]
        self.save()
        todo = [k for k in self.sections(e) if self.measured_any(k) and f"{k[0]} {k[1]}" not in c["done"] + c["failed"]]
        if not self.search_these(todo, c, "weekly search"):
            return
        if len(c["done"]) + len(c["failed"]) >= len([k for k in self.sections(e) if self.measured_any(k)]):
            if not c["done"]:           # an internet outage, for example: this must not count as the week's search
                st.update(cycle=None, search_failed=c["failed"])
                self.save()
                self.say("no section could be searched; the next run tries again")
                return
            report.build(self.out, self.say, freeze=True)
            st.update(last_cycle=c["started"], cycle=None, finished=st["finished"] + 1, search_failed=c["failed"])
            self.save()
            self.say("weekly search finished; dated list saved")

    def search_these(self, todo, c, word, tested=()):
        """Search these sections and note in c what is done. False when the day's time ran out first.
        tested: sections in which dips are also planted, to measure how many are found."""
        memory = machine.memory_gb()
        side = self.plan["searches_at_once"] or (1 if self.plan["local"] else max(1, min(self.cores // 3, int((memory - 3) // SEARCH_GB))))      # two at once filled a 32 GB desktop
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), NUMBA_NUM_THREADS=str(max(1, self.cores // side)), OPENBLAS_NUM_THREADS=str(max(1, self.cores // side)))
        self.say(f"{word}: {len(todo)} sections to go, {side} at a time")
        run = {}
        while todo or run:
            slow = np.median(c["took"][-20:]) * 1.3 if c["took"] else .3
            while todo and len(run) < side and self.time_left() > slow and self.may_start(run):
                if not self.room(SCRATCH_GB * (len(run) + 1) + 5):
                    self.problem(f"not enough disk for the {word}")
                    todo = []
                    break
                k = todo.pop(0)
                if os.path.exists(self.prepared(k)):
                    os.remove(self.prepared(k))
                w = open(os.path.join(self.folder(*k), "search.log"), "w")
                run[k] = (subprocess.Popen([sys.executable, "-m", "planetsearch", "section", "--folder", self.folder(*k)] + (["--test"] if k in tested else []), stdout=w, stderr=w, env=env), time.time())
            if not run:
                self.say("out of time for today; the search goes on tomorrow")
                return False
            for k in list(run):
                p, t = run[k]
                if p.poll() is None:
                    if self.time_left() < -.05:
                        p.kill()
                    continue
                del run[k]
                name = f"{k[0]} {k[1]}"
                if p.returncode == 0:
                    c["done"].append(name)
                    c["took"].append((time.time() - t) / 3600)
                    self.say(f"searched field {name} in {(time.time() - t) / 60:.1f} minutes")
                elif self.time_left() > 0:
                    c["tries"][name] = c["tries"].get(name, 0) + 1
                    if _short_of_memory(p.returncode, os.path.join(self.folder(*k), "search.log")):
                        side = max(1, side - 1)
                    if c["tries"][name] >= 2:
                        c["failed"].append(name)
                        self.problem(f"field {name} could not be searched: " + open(os.path.join(self.folder(*k), "search.log")).read().strip().split("\n")[-1][:200])
                    else:
                        todo.append(k)
                self.searched(k, name in c["done"])
                self.save()
            self.pause()
            time.sleep(1)
        return True

    def searched(self, k, ok):
        """Called after each try at one section."""

    # ---------- asteroids ----------

    def days(self):
        """Days since the first start, and days until the season ends."""
        t = now()
        first = min([s["start"] for s in self.money.d["sessions"].values()], default=t.timestamp())
        end = (dt.datetime.fromisoformat(self.plan["last_day"]).replace(tzinfo=dt.timezone.utc) - t).total_seconds() / 86400
        return max((t.timestamp() - first) / 86400, 0), max(end, 0)

    def asteroid_hours(self):
        """Hours the asteroid work may still take: its own limit, today's time, and never money the planet search will need."""
        if self.plan["local"]:
            return self.time_left()
        used = self.state.get("asteroid_hours", 0.) * self.rate()
        past, ahead = self.days()
        planets = (self.money.spent() - used) / past * ahead if past >= 3 else 0
        spare = self.money.left() - planets
        return min(self.time_left(), (self.plan["asteroid_dollars"] - used) / self.rate(), spare / self.rate())

    def asteroids(self, e):
        if self.plan["asteroid_dollars"] <= 0:
            return
        if sum(self.backlog.values()):
            self.say("asteroids wait: the planet search has not caught up")
            return
        if self.state["cycle"]:
            self.say("asteroids wait: the weekly planet search is not finished")
            return
        left = self.asteroid_hours()
        if left <= .1:
            self.say("asteroids wait: no time or money to spare for them today")
            return
        from . import asteroids
        t0, before, today = time.time(), self.state.get("asteroid_hours", 0.), self.f("asteroids")

        def note():
            self.state["asteroid_hours"] = before + (time.time() - t0) / 3600
            self.save()
        S = [k for k in self.sections(e) if os.path.exists(os.path.join(self.folder(*k), "stars.npz"))]
        ready = set()
        for f in sorted({k[0] for k in S}):
            try:
                q = e[e.field == f].sort_values("hours")
                d = next(k[1] for k in S if k[0] == f)
                asteroids.prepare(today, q, lambda x: archive.keys_for(self.state["program"], x, d, self.plan["filter"])[0],
                                  q.ra.median(), q.dec.median(), f, self.say)
                ready.add(f)
            except Exception as x:
                self.problem(f"asteroids in field {f} could not be prepared: {x}")
        todo = [k for k in S if k[0] in ready]
        memory = machine.memory_gb()
        side = max(1, min(self.cores, int((memory - 2) // ASTEROID_GB)))
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        self.say(f"asteroids: {len(todo)} sections, {side} at a time")
        run, tries, missed = {}, {}, 0
        while todo or run:
            note()
            left = self.asteroid_hours()
            while todo and len(run) < side and left > .1:
                if not self.room(8):
                    self.problem("not enough disk for the asteroid search")
                    todo = []
                    break
                k = todo.pop(0)
                w = open(os.path.join(self.folder(*k), "asteroids.log"), "w")
                run[k] = subprocess.Popen([sys.executable, "-m", "planetsearch", "asteroids", "--folder", self.folder(*k), "--today", today, "--minutes", f"{left * 60 - 3:.1f}"], stdout=w, stderr=w, env=env)
            if not run:
                missed = len(todo)
                break
            for k, p in list(run.items()):
                if p.poll() is None:
                    if left < -.05:
                        p.kill()
                    continue
                del run[k]
                if p.returncode and left > 0:
                    tries[k] = tries.get(k, 0) + 1
                    if _short_of_memory(p.returncode, os.path.join(self.folder(*k), "asteroids.log")):
                        side = max(1, side - 1)
                    if tries[k] < 2:
                        todo.append(k)
                    else:
                        self.problem(f"asteroids in field {k[0]} {k[1]} failed: " + open(os.path.join(self.folder(*k), "asteroids.log")).read().strip().split("\n")[-1][:200])
            time.sleep(1)
        if missed:
            self.say(f"asteroids: {missed} sections wait for tomorrow")
        self.state["moving"] = asteroids.summary(self.out, [self.folder(*k) for k in S], self.say)
        note()
        self.say(f"asteroids took {(time.time() - t0) / 3600:.2f} hours today")

    # ---------- handing back ----------

    def status(self, note):
        t, secs = now(), []
        for x in sorted(os.listdir(self.out)):
            f = os.path.join(self.out, x, "search.json")
            if os.path.exists(f):
                i = _read(f, {})
                secs.append({k: i.get(k) for k in ("section", "mode", "images", "hours", "stars", "searched", "dips", "bumps", "dips_passed", "bumps_passed", "changing", "position_error_arcsec")})
        days, end = self.days()
        spent = self.money.spent()
        s = dict(written=t.isoformat(timespec="seconds"), note=note, problems=self.problems, program=self.state["program"], fields=self.state["fields"], images_measured_today=self.measured,
                 images_waiting=int(sum(self.backlog.values())), waiting_by_section=self.backlog, weekly_searches_finished=self.state["finished"], weekly_search_under_way=bool(self.state["cycle"]),
                 hours_on_today=round((t - self.t0).total_seconds() / 3600, 2), spent_dollars=round(spent, 2), limit_dollars=self.plan["limit_dollars"], left_to_spend_dollars=round(self.money.left(), 2),
                 expected_total_dollars=round(spent + spent / days * end, 0) if days >= 3 else None, disk_gb=self.disk_gb(), disk_free_gb=round(self.disk().free / 2**30), sections_searched=secs,
                 moving_objects=self.state.get("moving"), asteroid_dollars=round(self.state.get("asteroid_hours", 0.) * self.rate(), 2), asteroid_limit_dollars=self.plan["asteroid_dollars"])
        _write(self.f("status.json"), s)
        return s

    def hand_back(self, note):
        """Small files only: no images and no brightness records."""
        s = self.status(note)
        z = self.f("results.zip")
        with zipfile.ZipFile(z + ".part", "w", zipfile.ZIP_DEFLATED) as w:
            w.write(self.f("status.json"), "status.json")
            w.writestr("log.txt", "".join(open(self.f("log.txt")).readlines()[-600:]))
            w.writestr("sections.csv", pd.DataFrame(s["sections_searched"]).to_csv(index=False))
            for n in ("report.html", "candidates.csv", "everything_tested.csv", "second_look.csv", "moving.html", "moving_objects.csv", "moving_observations.csv"):
                if os.path.exists(os.path.join(self.out, n)):
                    w.write(os.path.join(self.out, n), n)
            for d in sorted(x for x in os.listdir(self.out) if x.startswith("final-lists-")):
                for n in os.listdir(os.path.join(self.out, d)):
                    if n != "everything_tested.csv":
                        w.write(os.path.join(self.out, d, n), f"{d}/{n}")
        os.replace(z + ".part", z)
        self.cloud.put(z, "results.zip")
        self.cloud.put(z, f"by-day/{now():%Y-%m-%d}.zip")
        self.cloud.put(self.f("status.json"), "status.json")

    def work(self, e):
        self.measure(e)
        self.search(e)

    def run(self):
        me = open(self.f("lock"), "w")
        try:
            machine.lock(me)
        except BlockingIOError:
            sys.exit("today's work is already running")
        self.tick()
        stop = threading.Event()

        def clock():
            while not stop.wait(60):
                self.tick()
        threading.Thread(target=clock, daemon=True).start()
        note = "finished"
        try:
            if self.money.left() <= .5:
                note = "stopped: the spending limit is reached. The disk and its data are kept until you remove them"
                self.cloud.stop_waking()
            elif now().date() > dt.date.fromisoformat(self.plan["last_day"]):
                note = "stopped: the last day of the season has passed. The disk and its data are kept until you remove them"
                self.cloud.stop_waking()
            else:
                e = self.exposures()
                if not len(e) or not self.sections(e):
                    note = "no survey images yet"
                else:
                    self.work(e)
                    try:
                        self.asteroids(e)
                    except Exception as x:          # never let this harm the planet search
                        self.say(traceback.format_exc())
                        self.problem(f"the asteroid search stopped: {x}")
                    if self.money.left() <= .5:
                        note = "stopped: the spending limit is reached. The disk and its data are kept until you remove them"
                        self.cloud.stop_waking()
        except Exception as x:
            self.say(traceback.format_exc())
            self.problem(f"the day ended early: {x}")
            note = "ended early"
        self.say(note)
        self.tick()
        self.hand_back(note)
        stop.set()
        return note


def main(a):
    plan = json.load(open(a.settings))
    new = os.path.join(os.path.dirname(os.path.abspath(a.settings)), "limit")        # a limit changed later with season.sh
    if os.path.exists(new):
        plan["limit_dollars"] = float(open(new).read())
    if a.minutes:           # for boot.sh: how long the computer may stay on
        d = Day(plan, say=lambda *x, **k: None)
        d.tick()
        print(max(5, int(d.money.hours_left() * 60) + 5))
        return
    Day(plan).run()
