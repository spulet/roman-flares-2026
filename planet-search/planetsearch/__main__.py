"""Commands. Run `python -m planetsearch --help`."""
import argparse
import os
import sys
import time
import traceback

import pandas as pd

from . import archive, daily, report, season, steps
from .measure import Section

ALL = [f"wfi{i:02d}" for i in range(1, 19)]


def _exposures(a):
    """The program's exposure table. Re-read from the archive each time, so new images are picked up."""
    e = archive.exposures(a.program, a.filter)
    if not len(e):
        sys.exit(f"The archive has no {a.filter} images for program {a.program} yet.")
    return archive.group_fields(e)


def _mark(x):
    v = float(x)
    if not 0 < v < float("inf"):
        raise argparse.ArgumentTypeError("a pass mark must be a number above 0")
    return v


def cmd_find(a):
    print("Looking through every public program for images near the Milky Way center. This takes about a minute.")
    for p in archive.programs():
        e = archive.exposures(p, a.filter)
        if not len(e):
            continue
        e = archive.group_fields(e)
        if not a.all:
            e = e[e.ra.between(262, 272) & e.dec.between(-34, -24)]
        for f, g in e.groupby("field"):
            print(f"program {p}  field {f:3d}  {len(g):5d} images  {g.time.min():%Y-%m-%d %H:%M} to {g.time.max():%Y-%m-%d %H:%M}  center {g.ra.median():.3f} {g.dec.median():.3f}")


def cmd_list(a):
    e = _exposures(a)
    for f, g in e.groupby("field"):
        gap = g.time.sort_values().diff().dt.total_seconds().median() / 60
        print(f"field {f:3d}  {len(g):5d} images, usually {gap:.1f} minutes apart  {g.time.min():%Y-%m-%d %H:%M} to {g.time.max():%Y-%m-%d %H:%M}  center {g.ra.median():.4f} {g.dec.median():.4f}")


def _sections(a):
    fields = [int(x) for x in str(a.field).split(",")]
    dets = ALL if a.detector == "all" else [d if d.startswith("wfi") else f"wfi{int(d):02d}" for d in a.detector.split(",")]
    return [(f, d) for d in dets for f in fields]


def cmd_run(a):
    do = {"run": ("measure", "search", "check"), "measure": ("measure",), "search": ("search",), "check": ("check",)}[a.command]
    e = _exposures(a) if "measure" in do else None
    failed = []
    for f, d in _sections(a):
        t0 = time.time()
        folder = os.path.join(a.out, f"{a.program}_f{f}_{d}")
        print(f"field {f}, detector {d}", flush=True)
        try:
            s = Section(folder, a.program, f, d, a.filter)
            say = lambda *x: print(*x, flush=True)
            if "measure" in do:
                q = e[e.field == f]
                if a.until:
                    q = q[q.time < pd.Timestamp(a.until)]
                if a.every > 1:
                    q = q.sort_values("hours").iloc[::a.every]
                if len(q) < 10:
                    raise RuntimeError(f"field {f} has only {len(q)} images")
                s.build_star_list(q, a.cores, say)
                s.measure(q, a.cores, say)
            if "search" in do:
                steps.search(s, say, test=a.test, faintest=a.faintest, single=a.single, repeat=a.repeat)
            if "check" in do:
                steps.check(s, say, most=a.most)
            print(f"  done in {(time.time() - t0) / 60:.1f} minutes", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as x:
            failed.append(f"field {f} {d}: {x}")
            print(f"  FAILED: {x}", flush=True)
            if a.debug:
                traceback.print_exc()
    if "check" in do:
        try:
            report.build(a.out)
        except FileNotFoundError as x:
            print(x)
    if failed:
        sys.exit("These sections did not finish; run the same command again to retry them:\n  " + "\n  ".join(failed))


def cmd_report(a):
    report.build(a.out, freeze=a.save)


def cmd_section(a):
    """Search and check one section that is already measured; the daily run starts several of these side by side."""
    s = Section(a.folder)
    say = lambda *x: print(*x, flush=True)
    steps.search(s, say, test=a.test)
    steps.check(s, say)


def cmd_local(a):
    """The season's daily work on this computer: no rented computer, no account, no cost."""
    plan = dict(local=True, out=os.path.abspath(a.out), program=a.program, max_hours=a.hours, cores=a.cores, searches_at_once=a.searches, search_every_days=a.search_every,
                first_day=a.first_day, last_day="2100-01-01", until=a.until or "", min_images=a.min_images, first_search_after_days=a.first_search_after, asteroid_dollars=1. if a.asteroids else 0.,
                fields="auto" if a.field == "auto" else [int(f) for f in a.field.split(",")], detectors="all" if a.detector == "all" else [int(d) for d in a.detector.split(",")])
    if a.scratch:
        os.environ["PLANETSEARCH_SCRATCH"] = plan["scratch"] = os.path.abspath(a.scratch)      # the helpers inherit it
    daily.Day(plan).run()


def cmd_nightly(a):
    """The season on this computer with a morning report, a weekly report and the searching spread over the week."""
    from . import nightly
    plan = dict(out=os.path.abspath(a.out), program=a.program, cores=a.cores, first_day=a.first_day, detectors="all" if a.detector == "all" else [int(d) for d in a.detector.split(",")],
                fields="auto" if a.field == "auto" else [int(f) for f in a.field.split(",")])
    if a.scratch:
        os.environ["PLANETSEARCH_SCRATCH"] = plan["scratch"] = os.path.abspath(a.scratch)
    nightly.Night(plan).run()


def cmd_quick(a):
    from . import quick
    quick.look(Section(a.folder), lambda *x: print(*x, flush=True))


def cmd_speed(a):
    from . import speed
    speed.run(a.out, a.program, lambda *x: print(*x, flush=True))


def cmd_asteroids(a):
    from . import asteroids
    asteroids.section(a.folder, a.today, lambda *x: print(*x, flush=True), time.time() + a.minutes * 60 if a.minutes else None)


def main():
    p = argparse.ArgumentParser(prog="planetsearch", description="Search public Roman images for stars that dim the way a planet would make them.")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("find", help="which programs have images of the Milky Way center")
    f.add_argument("--all", action="store_true", help="show the whole sky, not just the Milky Way center")
    f.set_defaults(go=cmd_find)
    f_ = sub.add_parser("list", help="the fields of one program")
    f_.set_defaults(go=cmd_list)
    for n, h in (("run", "do everything for one or more sections"), ("measure", "only measure brightness; run again to add new images"),
                 ("search", "only search what has been measured"), ("check", "only check what the search found")):
        q = sub.add_parser(n, help=h)
        q.set_defaults(go=cmd_run)
        q.add_argument("--field", required=True, help="field number from `list`; several with commas")
        q.add_argument("--detector", default="all", help="1 to 18, several with commas, or all")
        q.add_argument("--out", default="results", help="folder for everything this program writes")
        q.add_argument("--cores", type=int, default=os.cpu_count())
        q.add_argument("--every", type=int, default=1, help="use only every Nth image")
        q.add_argument("--until", help="ignore images taken after this date, such as 2027-02-20")
        q.add_argument("--test", action="store_true", help="also add dips to real stars and count how many are found")
        q.add_argument("--faintest", type=float, default=21., help="faintest magnitude searched in a long watch")
        q.add_argument("--most", type=int, default=300, help="largest number of dips per section to check in the images")
        q.add_argument("--debug", action="store_true")
    for n in ("run", "search"):
        for m, usual, h in (("--single", season.SINGLE, "a single dip"), ("--repeat", season.REPEAT, "a repeating dip")):
            sub.choices[n].add_argument(m, type=_mark, help=f"strength {h} needs in a long watch (usually {usual}); higher means fewer false finds")
    for q in sub.choices.values():
        q.add_argument("--filter", default="f146")
    for n in ("list", "run", "measure", "search", "check"):
        sub.choices[n].add_argument("--program", required=True, help="program number from `find`")
    r = sub.add_parser("report", help="rebuild the page and table from checked sections")
    r.add_argument("--out", default="results")
    r.add_argument("--save", action="store_true", help="also save a dated copy that should never be changed")
    r.set_defaults(go=cmd_report)
    d = sub.add_parser("daily", help="one day's work on a rented computer; see server/season.sh")
    d.add_argument("--settings", required=True)
    d.add_argument("--minutes", action="store_true", help="only print how many minutes the computer may stay on")
    d.set_defaults(go=daily.main)
    c = sub.add_parser("local", help="one day's work of the season on this computer: measure new images, search once a week")
    c.add_argument("--out", required=True, help="folder for the season; needs about 9 GB for each section")
    c.add_argument("--scratch", help="folder on a fast disk for working copies, up to 30 GB; worth it if --out is on a hard disk")
    c.add_argument("--program", default="auto", help="program number; auto waits for the February survey")
    c.add_argument("--field", default="auto", help="field numbers with commas, or auto for all")
    c.add_argument("--detector", default="all", help="1 to 18, several with commas, or all")
    c.add_argument("--hours", type=float, default=14., help="stop after this many hours; the rest waits for the next run")
    c.add_argument("--cores", type=int, default=0, help="processor threads to use (default: all)")
    c.add_argument("--searches", type=int, default=0, help="sections searched side by side (default: 1; two did not fit in 32 GB)")
    c.add_argument("--search-every", type=float, default=7., help="days between full searches")
    c.add_argument("--first-search-after", type=float, default=3., help="days of data needed before the first search")
    c.add_argument("--first-day", default="2027-02-01", help="ignore older images")
    c.add_argument("--until", help="ignore images taken after this date")
    c.add_argument("--min-images", type=int, default=40, help="images a field needs before it counts")
    c.add_argument("--asteroids", action="store_true", help="also look for asteroids with the time that is left")
    c.set_defaults(go=cmd_local)
    c = sub.add_parser("nightly", help="one night and day of the season on this computer: morning report by 5 AM, ranked report on Saturday")
    c.add_argument("--out", required=True, help="folder for the season; needs about 9 GB for each section")
    c.add_argument("--scratch", help="folder on a fast disk for working copies, up to 30 GB")
    c.add_argument("--program", default="auto", help="program number; auto waits for the February survey")
    c.add_argument("--field", default="auto", help="field numbers with commas, or auto for all")
    c.add_argument("--detector", default="all", help="1 to 18, several with commas, or all")
    c.add_argument("--cores", type=int, default=0, help="processor threads to use (default: all)")
    c.add_argument("--first-day", default="2027-02-01", help="ignore older images")
    c.set_defaults(go=cmd_nightly)
    v = sub.add_parser("speed", help="time the internet connection and the disk, and say how much of the season this computer could do")
    v.add_argument("--out", required=True, help="a folder on the disk you would use")
    v.add_argument("--program", default="1054")
    v.set_defaults(go=cmd_speed)
    o = sub.add_parser("section", help="search and check one measured section folder")
    o.add_argument("--folder", required=True)
    o.add_argument("--test", action="store_true", help="also add dips to real stars and count how many are found")
    o.set_defaults(go=cmd_section)
    o = sub.add_parser("quick", help="a short look at the newest images of one measured section; the nightly run uses this")
    o.add_argument("--folder", required=True)
    o.set_defaults(go=cmd_quick)
    m = sub.add_parser("asteroids", help="look for moving objects in one measured section; the daily run uses this")
    m.add_argument("--folder", required=True)
    m.add_argument("--today", required=True, help="folder with today's orbits, made by the daily run")
    m.add_argument("--minutes", type=float, default=0, help="stop starting new work after this long")
    m.set_defaults(go=cmd_asteroids)
    from . import share
    share.add_to(sub)
    sub.choices["share"].set_defaults(go=share.main)
    a = p.parse_args()
    a.go(a)


if __name__ == "__main__":
    main()
