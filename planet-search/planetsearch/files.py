"""Write files so that a computer switched off at any moment leaves either the old file or the complete new one."""
import os
from contextlib import contextmanager


def _settle(path, how):
    if os.name == "nt" and os.path.isdir(path):      # Windows cannot open a folder this way, and does not need it
        return
    fd = os.open(path, how)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def keep(part, path):
    """Give a finished file its real name, but only once it is really on the disk."""
    _settle(part, os.O_RDWR)
    os.replace(part, path)
    _settle(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)


@contextmanager
def whole(path):
    """Gives a temporary name to write to, and keeps the file if nothing went wrong."""
    ext = os.path.splitext(path)[1]
    part = path + ".part" + (ext if ext in (".npz", ".npy") else "")       # numpy insists on its own endings
    yield part
    keep(part, path)
