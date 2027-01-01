# How to repeat the flare search

You need Python 3.12 or newer and about 5 GB of disk for one detector. No account is needed: the images are public. The example repeats detector 2, which holds LW-F2, and took 27 minutes on a 6-core computer with a fast connection.

From this folder:

```
python -m venv env
env\Scripts\python -m pip install -r planet-search\requirements.txt          (Linux and Mac: env/bin/python)
cd planet-search
..\env\Scripts\python -m planetsearch measure --program 1018 --field 3 --detector 2 --out ..\results\long-watch-rerun\after
cd ..
set ROMAN_HOME=%CD%                                                           (Linux and Mac: export ROMAN_HOME=$PWD)
env\Scripts\python flare_search.py 1018_f3_wfi02
```

`results/flares-long-watch/sections/1018_f3_wfi02/events.csv` then lists everything the search noticed. `rules.py` holds the checks a find must pass (`good`). LW-F2 is star 97094 at 80.201381, -69.471995; star numbers can change if the archive reissues the images, so match by position.

`image_check.py` and `long_check.py` are the image checks. `planetsearch/share.py` made the brightness tables, the second measurement and the outside checks.

**Magnitudes:** the search prints magnitudes from the light inside a small circle, which are about 0.4 too faint. `candidates.csv` uses the Roman project's own star lists instead (`star-type/star_type.py`).
