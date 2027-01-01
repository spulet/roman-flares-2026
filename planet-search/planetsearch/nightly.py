"""The season on your own computer, night by night. Started in the evening, one run does this:

  1. downloads and measures the new pictures
  2. takes a quick look at the newest pictures of every section
  3. writes the morning report, by 5 AM at the latest, whatever is finished by then
  4. on Saturday, writes the weekly report: every find ranked, compared with the week before, and a dated list
  5. searches a sixth of the sections completely, so that Sunday to Friday covers them all. Friday also searches the
     sections with the best finds again. Saturday catches up on what was missed

It stops by itself before the next evening. If it was stopped or cut off, starting it again carries on. It changes none of
its own rules: the Saturday report lists problems and suggestions, and a person decides."""
import datetime as dt
import glob
import html
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from . import daily, findings, machine, problems, report
from .files import whole

MORNING = dt.time(4, 45)        # the report is written at this time even if work is left, so that it is there by 5
WEEKLY = dt.time(5, 30)         # the same for Saturday's report, promised for 6
STOP = dt.time(19, 0)           # all work ends here, an hour before the next evening's start
SATURDAY, FRIDAY = 5, 4
AGAIN = 6                       # sections searched a second time on Friday
OLD, LATE = 5.5, 8.5            # days: when a section may be searched again, and when it counts as late
PLANET = 4.                     # percent: deeper quick finds are mostly pairs of stars and are only counted
SIDE = 2                        # quick looks at the same time
STATE = dict(nights={}, searched={}, tested={}, plan=None, weekly=None)

CSS = """:root{color-scheme:light dark;--bg:#f4f5f3;--card:#fff;--ink:#1d2523;--mut:#5d6965;--line:#dde2df;--go:#0b7a66;--warn:#a34a12;--dot:#5d6965;--dip:#c2410c}
@media(prefers-color-scheme:dark){:root{--bg:#121716;--card:#1b2220;--ink:#e6ecea;--mut:#9aa8a3;--line:#2d3734;--go:#4cc2a8;--warn:#f0a06a;--dot:#c9ced8;--dip:#ff9384}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif}main{max-width:980px;margin:auto;padding:32px 18px 70px}
h1{font-size:28px;line-height:1.2;margin:0 0 6px}h2{font-size:20px;margin:36px 0 8px}h3{font-size:16px;margin:18px 0 0;overflow-wrap:anywhere}p{max-width:72ch;margin:6px 0}.m{color:var(--mut);font-size:14px}.go{color:var(--go)}.warn{color:var(--warn)}
.t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px}th{text-align:left;color:var(--mut);font-weight:600}td,th{padding:7px 14px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}td.n{font-variant-numeric:tabular-nums}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,290px),1fr));gap:14px}.g>div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px}.g p{font-size:14px}.g h3{margin:0}svg{width:100%;display:block;margin-top:8px}text{fill:var(--mut);font-size:11px}"""
e = lambda x: html.escape(str(x))
many = lambda n, one, more=None: f"{n:,} {one if n == 1 else more or one + 's'}"


def table(head, rows):
    return ('<div class="t"><table><thead><tr>' + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f'<td class="n">{e(c)}</td>' for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")


def page(path, title, parts):
    with whole(path) as part, open(part, "w", encoding="utf-8") as f:
        f.write(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{e(title)}</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><main>{"".join(parts)}</main></body></html>')


def problem_list(P):
    return "".join(f'<h3>{e(p["title"])}{"" if not p["fixed"] else " (gone since " + e(p["fixed"]) + ")"}</h3><p>{e(p["text"][:1].upper() + p["text"][1:300])}.</p><p class="m">Effect: {e(p["effect"])} Seen on {many(len(p["days"]), "day")}, first {e(p["first"])}.</p>'
                   + ("" if p["fixed"] else f'<p><b>Suggested next step:</b> {e(p["step"])}</p>') for p in P)


class Night(daily.Day):
    def __init__(self, plan, say=print):
        """plan["clock"]: pretend that it is now this time, for practice runs."""
        self.shift = dt.datetime.fromisoformat(plan["clock"]) - dt.datetime.now() if plan.get("clock") else dt.timedelta(0)
        t = dt.datetime.now() + self.shift
        self.day = (t + dt.timedelta(hours=12)).date()                          # the morning this run works towards
        stop = dt.datetime.combine(self.day, STOP)
        if t >= stop:           # cannot happen with a 12-hour look ahead and a 7 PM stop, unless STOP is changed
            stop += dt.timedelta(days=1)
        hours = (stop - t).total_seconds() / 3600
        plan = {**plan, "local": True, "last_day": "2100-01-01", "max_hours": min(plan.get("max_hours") or hours, hours)}
        super().__init__(plan, say)
        for k, v in STATE.items():
            self.state.setdefault(k, type(v)() if isinstance(v, dict) else v)
        self.began, self.reported, self.first_look = t, False, True
        self.book = daily._read(self.f("problems.json"), {})
        n = self.state["nights"].setdefault(self.key, dict(start=time.time(), left_before=sum(self.state.get("waiting", {}).values()), received=0))
        n.setdefault("runs", 0)
        n["runs"] += 1
        self.night = n

    @property
    def key(self): return self.day.isoformat()
    def clock(self): return dt.datetime.now() + self.shift
    def stamp(self): return self.clock().isoformat(timespec="seconds")
    def at(self, t): return dt.datetime.combine(self.day, t)
    def name(self, k): return f"{k[0]} {k[1]}"

    def problem(self, x):
        super().problem(x)
        problems.note(self.book, x, self.key, self.stamp())
        self.keep_book()

    def keep_book(self): daily._write(self.f("problems.json"), self.book)

    # ---------- the night's work ----------

    def sizes(self, S):
        super().sizes(S)
        if self.first_look:             # what there is to do tonight, before anything is measured
            self.first_look = False
            self.night["received"] = max(self.night["received"], self.tonight()[0] + sum(self.backlog.values()))
        self.state["waiting"] = self.backlog
        self.save()

    def tonight(self):
        """Pictures measured and pictures not usable since the night began, over all sections, also in earlier runs of the same night."""
        n = bad = 0
        for f in glob.glob(os.path.join(self.out, "*", "light", "*.csv")):
            if os.path.getmtime(f) >= self.night["start"] and os.path.exists(f[:-4] + ".npz"):
                p = pd.read_csv(f, usecols=["problem"], keep_default_na=False).problem
                n, bad = n + len(p), bad + int((p != "").sum())
        return n, bad

    def pause(self):
        """Reports are written on time, even in the middle of other work."""
        t = self.clock()
        if not self.reported and t >= self.at(MORNING):
            self.morning()
        if self.reported and self.weekly_due() and t >= self.at(WEEKLY):
            self.weekly()

    def work(self, x):
        self.exposed = x
        self.measure(x)
        self.pause()
        self.quick(x)
        self.night["quick_done"] = True
        if not self.reported:
            self.morning()
        if self.weekly_due():
            self.weekly()
        self.full(x)

    def quick(self, x):
        """A short look at the newest pictures of every section that got any."""
        todo = [k for k in self.sections(x) if self.measured_any(k)]
        todo = [k for k in todo if self.newest(k) > self.newest(k, "quick.json")]
        if not todo:
            return
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), NUMBA_NUM_THREADS=str(max(1, self.cores // SIDE)), OPENBLAS_NUM_THREADS=str(max(1, self.cores // SIDE)))
        self.say(f"quick check: {len(todo)} sections")
        t0, run, failed, total = time.time(), {}, [], len(todo)
        while todo or run:
            while todo and len(run) < SIDE and self.time_left() > .1 and (not run or machine.memory_gb(free=True) > 6):
                if not self.room(5):
                    self.problem("not enough disk for the quick check")
                    todo = []
                    break
                k = todo.pop(0)
                w = open(os.path.join(self.folder(*k), "quick.log"), "w")
                run[k] = subprocess.Popen([sys.executable, "-m", "planetsearch", "quick", "--folder", self.folder(*k)], stdout=w, stderr=w, env=env)
            if not run:
                break
            for k, p in list(run.items()):
                if p.poll() is None:
                    if self.time_left() < -.05:
                        p.kill()
                    continue
                del run[k]
                if p.returncode:
                    failed.append(self.name(k))
            self.pause()
            time.sleep(.2)
        if failed:
            self.problem(f"the quick check failed in {len(failed)} sections: field {', field '.join(failed[:4])}{' and others' if len(failed) > 4 else ''}")
        self.say(f"quick check: {total - len(todo) - len(failed)} sections done in {(time.time() - t0) / 60:.1f} minutes")

    def newest(self, k, name=None):
        F = [os.path.join(self.folder(*k), name)] if name else glob.glob(os.path.join(self.folder(*k), "light", "*.npz"))
        return max([os.path.getmtime(f) for f in F if os.path.exists(f)], default=0)

    # ---------- the full search, a sixth a day ----------

    def age(self, k):
        t = self.state["searched"].get(self.name(k))
        return (self.clock() - dt.datetime.fromisoformat(t)).total_seconds() / 86400 if t else np.inf

    def choose(self, x):
        """The sections for today's full search."""
        if (x.time.max() - x.time.min()).total_seconds() / 86400 < self.plan["first_search_after_days"]:
            return []
        S = [k for k in self.sections(x) if self.measured_any(k)]
        S.sort(key=lambda k: (-min(self.age(k), 999) // 1, k))                     # longest ago first, then field by field
        if self.day.weekday() == SATURDAY:
            return [k for k in S if self.age(k) >= OLD + 1]                        # only what the week missed
        q = [k for k in S if self.age(k) >= OLD][:int(np.ceil(len(S) / 6))]
        if self.day.weekday() == FRIDAY:
            q += [k for k in self.best() if k in S and k not in q][:AGAIN]
        return q

    def best(self):
        """Sections with the most promising finds, best first."""
        t = findings.read_table(self.f("ledger.csv"))
        t = t[(t.week == t.week.max()) & (t.level <= 2)] if len(t) else t
        out = []
        for s in t.sort_values(["level", "strength"], ascending=[True, False]).section if len(t) else []:
            _, f, d = str(s).split("_")
            if (int(f[1:]), d) not in out:
                out.append((int(f[1:]), d))
        return out

    def full(self, x):
        p = self.state["plan"]
        if not p or p["day"] != self.key:
            p = self.state["plan"] = dict(day=self.key, todo=[list(k) for k in self.choose(x)], done=[], tries={}, failed=[], took=(p or {}).get("took", [])[-40:])
            self.save()
        todo = [tuple(k) for k in p["todo"] if self.name(k) not in p["done"] + p["failed"]]
        if not todo:
            self.say("no section is due for a full search today")
            return
        # dips are planted in one section a day, a different one each time, to measure how many the search finds
        test = [] if p["done"] else sorted(todo, key=lambda k: self.state["tested"].get(self.name(k), ""))[:1]
        for k in test:
            p["test"] = self.name(k)
        if self.search_these(todo, p, "full search", tested=test):
            self.say(f"full search: {len(p['done'])} sections done today")

    def searched(self, k, ok):
        if ok:
            self.state["searched"][self.name(k)] = self.stamp()
            if self.state["plan"].get("test") == self.name(k):
                self.state["tested"][self.name(k)] = self.key

    # ---------- the morning report ----------

    def checks(self):
        """Things no single step notices."""
        waiting = sum(self.backlog.values())
        if waiting:
            self.problem(f"could not keep up: {waiting:,} pictures are still waiting")
        n, bad = self.tonight()
        if n >= 20 and bad > .05 * n:
            self.problem(f"{bad:,} of {n:,} pictures were not usable")
        N = sorted(d for d in self.state["nights"] if d < self.key)
        if N:
            missed = (self.day - dt.date.fromisoformat(N[-1])).days - 1
            if missed > 0:
                self.problem(f"the program did not run for {many(missed, 'night')} after {N[-1]}")
        late = [k for k, t in self.state["searched"].items() if (self.clock() - dt.datetime.fromisoformat(t)).total_seconds() / 86400 > LATE]
        if late:
            self.problem(f"{many(len(late), 'section has', 'sections have')} not been searched for more than a week")
        gone = []
        for f in glob.glob(os.path.join(self.out, "*", "search.json")):
            c = os.path.join(os.path.dirname(f), "candidates.csv")
            if os.path.exists(c) and pd.read_csv(c, usecols=["catalogs"]).catalogs.astype(str).str.startswith("not").any():
                gone.append(os.path.basename(os.path.dirname(f)))
        if gone:
            self.problem(f"the lists of known stars could not be reached for {many(len(gone), 'section')}")
        done = {tuple([int(k.split()[0]), k.split()[1]]): t for k, t in self.state["searched"].items()}
        problems.settle(self.book, self.key, self.began.isoformat(timespec="seconds"), done)
        self.keep_book()

    def early(self):
        """Finds of the quick check: new planet-like dips, how many others there were, and expected dips."""
        new, deep, again, up, exp, looked, late = [], 0, 0, 0, [], 0, 0
        seen = daily._read(self.f("quick-seen.json"), [])
        old = [x for x in seen if x[2] != self.key]
        pos = np.array([x[:2] for x in old], float).reshape(-1, 2)
        C = findings.read_table(os.path.join(self.out, "candidates.csv"))
        if len(C):
            pos = np.r_[pos, C[["ra", "dec"]].values]
        add = []
        for f in sorted(glob.glob(os.path.join(self.out, "*", "quick.json"))):
            if os.path.getmtime(f) < self.night["start"]:
                late += 1
                continue
            q = daily._read(f, {})
            looked += not q.get("note")
            up += q.get("upside_down", 0)
            exp += q.get("expected", [])
            for r in q.get("dips", []):
                add.append([r["ra"], r["dec"], self.key])
                if r["depth_pct"] > PLANET:
                    deep += 1
                elif len(pos) and np.hypot((pos[:, 0] - r["ra"]) * np.cos(np.radians(r["dec"])), pos[:, 1] - r["dec"]).min() * 3600 < .5:
                    again += 1
                else:
                    new.append({**r, "section": q["section"]})
        daily._write(self.f("quick-seen.json"), old + add)
        return dict(new=sorted(new, key=lambda r: -r["strength"]), deep=deep, again=again, up=up, expected=exp, looked=looked, late=late)

    def disk_words(self, n):
        """How long the disk lasts at the pace of the last nights."""
        free = self.disk().free / 1e9
        N = [v.get("used_gb", 0) for _, v in sorted(self.state["nights"].items())[-7:]]
        pace = np.mean([v for v in N if v > 0]) if any(v > 0 for v in N) else 0
        return f"{free:,.0f} GB free" + (f", enough for {'more than 100' if free > 100 * pace else f'about {free / pace:.0f}'} more nights like the last ones" if pace else "")

    def morning(self):
        """Write today's page. A problem here must never stop the real work."""
        self.reported = True
        try:
            self._morning()
        except Exception as x:
            self.say(traceback.format_exc())
            self.problem(f"the morning report could not be written: {x}")

    def _morning(self):
        self.checks()
        n, bad = self.tonight()
        self.night.update(measured=n, unusable=bad, used_gb=round(sum(os.path.getsize(f) for f in glob.glob(os.path.join(self.out, "*", "light", "*.npz")) if os.path.getmtime(f) >= self.night["start"]) / 1e9, 2))
        self.save()
        waiting, q, x = sum(self.backlog.values()), self.early(), getattr(self, "exposed", pd.DataFrame())
        now_open, fixed = problems.order(self.book, (self.day - dt.timedelta(days=1)).isoformat())
        P = [f"<h1>{'Everything is up to date' if n and not waiting and not now_open else 'No new pictures' if not n and not waiting and not now_open else many(len(now_open), 'thing') + ' to know about' if now_open else 'Still catching up'}</h1>",
             f'<p class="m">Morning report for {self.day:%A, %B %d, %Y}. Written {self.clock():%I:%M %p}, New York time.</p>'.replace(" 0", " ")]
        P.append(f"<p>{many(n, 'picture')} measured, {many(bad, 'was', 'were')} not usable, and {waiting:,} still wait.</p>")
        rows = [("Pictures to do tonight", f"{self.night['received']:,}" + (f" ({self.night['left_before']:,} left from before)" if self.night["left_before"] else "")), ("Measured", f"{n:,}"), ("Not usable", f"{bad:,}"), ("Still waiting", f"{waiting:,}")]
        if len(x):
            rows.append(("Newest picture taken", f"{x.time.max():%B %d, %H:%M} universal time"))
        rows += [("Season so far", f"{len(x):,} telescope pointings in {many(x.field.nunique(), 'field')}" if len(x) else "none"), ("Time used", f"{(self.clock() - self.began).total_seconds() / 3600:.1f} hours"), ("Disk", self.disk_words(n))]
        P += ["<h2>Pictures</h2>", '<p class="m">One telescope pointing gives one picture for each detector.</p>', table(("", ""), rows)]
        P.append("<h2>Problems</h2>" + (problem_list(now_open) if now_open else "<p>None open.</p>"))
        if fixed:
            P.append("<h2>Went away by itself</h2>" + problem_list(fixed))
        P.append("<h2>Early finds, not reviewed</h2>")
        if q["looked"]:
            P.append(f"<p>The quick check looked at the newest pictures of {many(q['looked'], 'section')}. It does not check the pictures or the lists of known stars, so nothing here counts until the full search confirms it.</p>")
            P.append(f"<p>{many(len(q['new']), 'new dip')} up to {PLANET:g}% deep. Not listed: {q['deep']:,} deeper ones, mostly pairs of stars, and {q['again']:,} on stars already seen. {many(q['up'], 'upside-down dip')} passed the same test, which shows how many are false.</p>")
            if q["new"]:
                P.append(table(("Position", "Magnitude", "Depth", "Hours", "Strength", "Middle (universal time)", "Section"),
                               [(f"{r['ra']:.5f}, {r['dec']:.5f}", f"{r['mag']:.1f}", f"{r['depth_pct']:.1f}%", f"{r['length_hours']:.1f}" + ("" if r["whole_dip_seen"] else ", part seen"), f"{r['strength']:.0f}", r["when_utc"], r["section"]) for r in q["new"][:20]]))
                if len(q["new"]) > 20:
                    P.append(f'<p class="m">The strongest 20 of {len(q["new"])} are shown.</p>')
            if q["expected"]:
                P += ["<h3>Did the repeating candidates dip again on time?</h3>", table(("Candidate", "Expected (universal time)", "Expected depth", "Measured", "Result"), [(r["name"], r["when_utc"], f"{r['expected_pct']:.1f}%", f"{r['measured_pct']:.1f}%", r["result"]) for r in sorted(q["expected"], key=lambda r: r["result"])[:40]])]
        else:
            P.append("<p>The quick check has not finished, so its finds will be in tomorrow's report.</p>" if waiting or not self.night.get("quick_done") else "<p>No section had enough new pictures for a quick look.</p>")
        p, s = self.state["plan"], self.state["searched"]
        P.append("<h2>Full search</h2>")
        if p:
            P.append(f"<p>Last search day, {e(p['day'])}: {many(len(p['done']), 'section')} searched of {len(p['todo'])} planned{', ' + str(len(p['failed'])) + ' failed' if p['failed'] else ''}.</p>")
            N = []
            for k in p["done"]:
                f = os.path.join(self.folder(int(k.split()[0]), k.split()[1]), "candidates.csv")
                t = pd.read_csv(f) if os.path.exists(f) else []
                N += [(findings.level(r), r) for r in t[t.kind == "dip"].itertuples()] if len(t) else []
            N = sorted([(a[0], -r.strength, a[1], r) for a, r in N if a and a[0] <= 2], key=lambda a: a[:2])
            if N:
                P.append(f"<p>These {len(N)} finds from that day look promising so far. Saturday's report ranks them properly.</p>")
                P.append(table(("Name", "Position", "Depth", "Cycle", "Why"), [(r.name, f"{r.ra:.5f}, {r.dec:.5f}", f"{r.depth_pct:.1f}%", f"{r.cycle_days:.4f} days" if np.isfinite(r.cycle_days) else "", why) for _, _, why, r in N[:20]]))
        if len(x):
            k = self.choose(x) if not p or p["day"] != self.key else [tuple(a) for a in p["todo"]]
            F = sorted({a[0] for a in k})
            P.append(f"<p>Today: {many(len(k), 'section')}{' in field ' + ', '.join(map(str, F)) if k else ''}. {len(s)} of {len(self.sections(x))} sections have had a full search.</p>")
        os.makedirs(os.path.join(self.out, "morning"), exist_ok=True)
        page(os.path.join(self.out, "morning", self.key + ".html"), "Morning report " + self.key, P)
        self.night["reported"] = self.stamp()
        self.save()
        self.say(f"morning report written: morning/{self.key}.html")

    # ---------- the weekly report ----------

    def saturday(self):
        return self.day - dt.timedelta(days=(self.day.weekday() - SATURDAY) % 7)

    def weekly_due(self):
        """Saturday, or the first run after a Saturday that was missed."""
        sat = self.saturday().isoformat()
        if self.state["weekly"] and self.state["weekly"] >= sat:
            return False
        s = [t for t in self.state["searched"].values() if t[:10] >= (self.saturday() - dt.timedelta(days=7)).isoformat()]
        return bool(s) and (self.day.weekday() == SATURDAY or min(s)[:10] < sat)

    def weekly(self):
        try:
            self._weekly()
        except Exception as x:
            self.say(traceback.format_exc())
            self.problem(f"the weekly report could not be written: {x}")
        self.state["weekly"] = self.saturday().isoformat()              # tried once; a failure is in the problem list
        self.save()

    def _weekly(self):
        week = self.saturday().isoformat()
        report.build(self.out, self.say, freeze=True)
        S, C = report.gather(self.out)
        searched = {f"{self.state['program']}_f{k.split()[0]}_{k.split()[1]}": t for k, t in self.state["searched"].items()}
        T, up, gone, book = findings.rank(C, findings.read_table(self.f("ledger.csv")), week, searched)
        since = (self.saturday() - dt.timedelta(days=7)).isoformat()
        mine = [k for k, t in searched.items() if t[:10] >= since]
        tested = [f"{self.state['program']}_f{k.split()[0]}_{k.split()[1]}" for k, t in self.state["tested"].items() if t >= since]
        known, found = findings.known_stars(self.out, mine)
        n = {k: int((T.level == k).sum()) for k in findings.LEVELS}
        dips, bumps = sum(n[k] for k in (1, 2, 3)), sum(up[k] for k in (1, 2, 3))
        if bumps >= 10 and bumps > .5 * dips:
            self.problem(f"{bumps} upside-down dips passed against {dips} real ones")
        Q = findings.read_table(self.f("quality.csv"))
        Q = Q[Q.week < week] if len(Q) else Q
        hit = findings.planted(self.out, tested)
        row = dict(week=week, sections=len(mine), **{f"level{k}": n[k] for k in n}, upside_down=bumps, known=known, known_found=found, **{"planted " + k: v for k, v in hit.items()})
        Q = pd.concat([x for x in (Q, pd.DataFrame([row])) if len(x)], ignore_index=True)
        open_, fixed = problems.order(self.book, since)
        P = [f"<h1>{many(n[1], 'strong candidate')}, {n[2]:,} promising</h1>", f'<p class="m">Weekly report for Saturday, {self.saturday():%B %d, %Y}. Written {self.clock():%B %d, %I:%M %p}, New York time.</p>'.replace(" 0", " "),
             "<p>These are candidates, not discoveries. A person still has to look at each one.</p>"]
        moved = {m: int((T.move == m).sum()) for m in ("new", "up", "down")}
        P.append(f"<p>{many(moved['new'], 'star is', 'stars are')} new on the list, {moved['up']} moved up, {moved['down']} moved down, and {len(gone)} from last week did not come back.</p>")
        P += ["<h2>The ranking</h2>", table(("Level", "Stars", "New", "Moved up", "Moved down", "Upside-down dips"), [(f"{k}. {v}", n[k], *(int(((T.level == k) & (T.move == m)).sum()) for m in ("new", "up", "down")), up[k] if k <= 4 else "") for k, v in findings.LEVELS.items()]),
              '<p class="m">No planet can make an upside-down dip. Their number at each level shows about how many finds there are false.</p>']
        words = dict(new="New", same="Same level as before", up="Moved up from level {}", down="Moved down from level {}")
        for k in (1, 2):
            g = T[T.level == k]
            P.append(f"<h2>{k}. {findings.LEVELS[k]}</h2>" + ("<p>None this week.</p>" if not len(g) else f'<p class="m">The strongest 24 of {len(g)} are drawn.</p>' if len(g) > 24 else ""))
            if len(g):
                P.append('<div class="g">')
                for i, r in g.head(24).iterrows():
                    cyc = f", every {r.cycle_days:.4f} days, seen {int(r.times_seen)} times" if np.isfinite(r.cycle_days) else ""
                    unsure = "" if r.catalogs == "checked" else "<p>Not checked against every list of known stars.</p>"
                    note = unsure + (f"<p>{e(r.caution[:1].upper() + r.caution[1:])}.</p>" if isinstance(r.caution, str) and r.caution else "")
                    size = f"<p>At least {r.object_size_from:.1f} to {r.object_size_to:.1f} Jupiters wide.</p>" if np.isfinite(r.object_size_jupiters) else ""
                    P.append(f'<div><h3>{e(r.id)}</h3><p><b>{e(words[r.move].format("" if not np.isfinite(r.last_level) else int(r.last_level)))}</b>. {e(r.reason[:1].upper() + r.reason[1:])}.</p><p>{r.depth_pct:.1f}% deep{cyc}. Magnitude {r.mag:.1f}. {r.ra:.5f}, {r.dec:.5f}</p>'
                             f'{report._plot(r, r["_hours"], int(r["_step"]))}{size}{note}<p class="m">{e(r["name"])}, searched {e(str(r.searched)[:10])}</p></div>')
                P.append("</div>")
        for k in (3, 4, 5):
            g = T[T.level == k]
            P.append(f"<h2>{k}. {findings.LEVELS[k]}</h2>" + ("<p>None this week.</p>" if not len(g) else ""))
            if len(g):
                P.append(table(("Star", "Position", "Depth", "Cycle", "Change", "Why"), [(r.id, f"{r.ra:.5f}, {r.dec:.5f}", f"{r.depth_pct:.1f}%", f"{r.cycle_days:.4f} days" if np.isfinite(r.cycle_days) else "", r.move, r.known_as if k == 5 and isinstance(r.known_as, str) else r.reason) for r in g.head(25).itertuples()]))
                if len(g) > 25:
                    P.append(f'<p class="m">The strongest 25 of {len(g):,} are shown. The table file has all of them.</p>')
        if len(gone):
            P += ["<h2>Did not come back</h2><p>These were in last week's levels 1 to 3. Their section was searched again and they did not pass.</p>", table(("Star", "Last level", "Position", "Depth"), [(r.id, int(r.level), f"{r.ra:.5f}, {r.dec:.5f}", f"{r.depth_pct:.1f}%") for r in gone.head(40).itertuples()])]
        P.append("<h2>How well the search is doing</h2>")
        prior = Q[Q.week < week].iloc[-1] if (Q.week < week).any() else None
        get = lambda r, c: "" if r is None or c not in r or pd.isna(r[c]) else r[c]
        share = lambda r: "" if r is None or not r.known else f"{100 * r.known_found / r.known:.0f}% of {int(r.known):,}"
        here = Q.iloc[-1]
        rows = [("Sections searched", int(here.sections), "" if prior is None else int(prior.sections)), ("Upside-down dips against real ones, levels 1 to 3", f"{bumps} to {dips}", "" if prior is None else f"{int(prior.upside_down)} to {int(prior.level1 + prior.level2 + prior.level3)}"),
                ("Known eclipsing stars reported", share(here) or "not checked", share(prior))]
        rows += [(f"Planted dips found, {c[8:]} deep", f"{get(here, c)}%" if get(here, c) != "" else "not tested", f"{get(prior, c)}%" if get(prior, c) != "" else "") for c in Q if c.startswith("planted ")]
        P += [table(("", "This week", "Last week"), rows), f'<p class="m">Many known eclipsing stars change too little or too slowly for the search, so what matters is whether this share holds steady. Dips were planted in {many(len(tested), "section")}.</p>']
        P.append("<h2>Problems and next steps</h2>" + (problem_list(open_) if open_ else "<p>No open problems.</p>"))
        if fixed:
            P.append("<h2>Problems that went away this week</h2>" + problem_list(fixed))
        P.append('<h2>Rules in use</h2><p>The program never changes its own rules. Each change is made by a person, tested first, and dated here, so that a new rule is not mistaken for a new find.</p>' + table(("Date", "Change"), findings.RULES[::-1]))
        d = os.path.join(self.out, "weekly")
        os.makedirs(d, exist_ok=True)
        findings.keep_table(T.drop(columns=[c for c in T if c.startswith("_")]), os.path.join(d, week + ".csv"))
        findings.keep_table(Q, self.f("quality.csv"))
        page(os.path.join(d, week + ".html"), "Weekly report " + week, P)
        findings.keep_table(book, self.f("ledger.csv"))             # last, so that a report cut short is simply made again
        self.say(f"weekly report written: weekly/{week}.html: {n[1]} strong, {n[2]} promising, {n[3]} to watch")

    def hand_back(self, note):
        if not self.reported:           # nothing could be done tonight: say so
            self.morning()
        super().hand_back(note)

    def run(self):
        machine.keep_awake()
        try:
            return super().run()
        finally:
            machine.keep_awake(False)
