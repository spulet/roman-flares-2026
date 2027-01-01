"""Search public Roman Space Telescope images for stars that dim the way a planet would make them."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one process per core is used instead
__version__ = "1.0"
