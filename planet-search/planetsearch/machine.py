"""The few things that Windows and Linux do differently: memory size, and allowing only one run at a time."""
import os


def memory_gb(free=False):
    """Memory of this computer in GB, or with free=True what is unused right now."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                        ("total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "free_extended")]
        s = Status()
        s.length = ctypes.sizeof(s)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise OSError("Windows did not say how much memory there is")
        return (s.free if free else s.total) / 2**30
    if free:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 2**20
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def keep_awake(on=True):
    """Ask Windows not to fall asleep while this program runs. It changes no setting, and ends with the program."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def lock(f):
    """Lock an open file until this program ends. Raises BlockingIOError if another run holds it."""
    if os.name == "nt":
        import msvcrt
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise BlockingIOError("locked by another run") from None
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
