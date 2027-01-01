"""Remembers what went wrong, whether it went away by itself, and what to do about it."""
import re

# words in the message, what kind of problem it is, what it means, what to do. The first match counts
KINDS = [
    (r"picture.* waiting|could not keep up", "Behind with the pictures", "The newest pictures are not searched yet. They are not lost.", "Nothing, if it is one night. If it lasts three nights, search fewer detectors or find out what slowed the connection."),
    (r"program did not run", "A night without a run", "That night's pictures were measured later. Nothing is lost.", "Check that the computer was on and awake, and whether Windows restarted for updates."),
    (r"disk", "Disk space", "Work stops when a disk is full. Records already made are safe.", "Free space on the disk that is named, or stop measuring some detectors."),
    (r"could not be searched", "A section could not be searched", "New dips there will be missed until it is searched.", "Look at search.log in the section's folder. It is tried again on the next search day."),
    (r"could not be measured|could not be opened", "A section could not be measured", "Its new pictures wait. They are tried again every night.", "If it does not clear in two nights, look at the log for that section."),
    (r"catalog|lists of known stars", "Lists of known stars not reached", "A star that is already known could be ranked as new.", "It is tried again with the next search. Do not trust a new candidate in these sections until then."),
    (r"not usable", "Many unusable pictures", "There is less data, so dips on that day are easier to miss.", "Compare with the telescope's own notes. If it lasts, look at the pictures by eye."),
    (r"not been searched for", "Searching is late", "Finds in these sections are older than a week.", "The Saturday catch-up should clear it. If not, search fewer sections or start earlier."),
    (r"upside-down", "Too many false finds", "A large share of this week's finds may be false.", "Consider raising the pass marks SINGLE and REPEAT. Test it on old pictures first, and note the date."),
    (r"quick check", "The quick check failed", "Early finds may be missing. The full search is not affected.", "Look at the log. The full search covers the same pictures."),
    (r"day ended early", "The run stopped early", "Work after that point waited for the next run.", "Look at the end of the log. If it happens twice, the program needs a fix."),
    (r"asteroid", "Asteroid search", "The planet search is not affected.", "Look at the log."),
]


def kind(text):
    for words, title, effect, step in KINDS:
        if re.search(words, text):
            return title, effect, step
    return "Something else", "Not known.", "Look at the log."


def _key(text):
    place = re.search(r"field \d+ (wfi\d+)?", text)
    return kind(text)[0] + (" / " + place[0].strip() if place else "")


def note(book, text, day, when):
    """Add a problem to the book (a dict), or count it again."""
    title, effect, step = kind(text)
    p = book.setdefault(_key(text), dict(title=title, effect=effect, step=step, first=day, days=[], fixed=None))
    if day not in p["days"]:
        p["days"].append(day)
    p.update(text=text, last=when, fixed=None)


def settle(book, day, started, searched):
    """A problem that did not come back in this run counts as gone. One with a search only when that section was searched since."""
    for key, p in book.items():
        if p["fixed"] or p["last"] >= started:
            continue
        if p["title"] == "A section could not be searched":
            place = key.split(" / ")[-1].split()
            if len(place) == 3 and searched.get((int(place[1]), place[2]), "") <= p["last"]:
                continue
        if "full search" in p["text"] and max(searched.values(), default="") <= p["last"]:      # no search since, so nobody knows yet
            continue
        p["fixed"] = day


def order(book, since):
    """(still open, fixed since that day), newest first."""
    P = sorted(book.values(), key=lambda p: p["last"], reverse=True)
    return [p for p in P if not p["fixed"]], [p for p in P if p["fixed"] and p["fixed"] >= since]
