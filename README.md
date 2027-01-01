# Candidate stellar flares in Roman Space Telescope images

The programs behind [10.5281/zenodo.25856453](https://doi.org/10.5281/zenodo.25856453): a search for short brightenings of faint stars in the 21-hour Roman watch of November 29-30, 2026 (program 1018, field 3, F146). The images are public. The brightness tables and outside checks are in the Zenodo record.

Seven candidates were found. Six had been posted earlier by other people, who are credited in `candidates.csv`. For one, **LW-F2** (Roman J052048.33-692819.2), no earlier post was found. All are candidates, not confirmed discoveries. Analysis and writing were done with Super Intelligence (SI) assistance.

| File | What |
|---|---|
| `HOW-TO-REPEAT.md` | how to repeat the search on one detector |
| `flare_search.py`, `rules.py` | the search, and the checks a find must pass |
| `image_check.py`, `long_check.py` | the image checks |
| `planet-search/` | downloads the images and measures the stars |
| `candidates.csv` | the seven candidates |
| `photutils-check/` | LW-F2 measured again with photutils |

## The photutils check

`photutils-check/check.py` measures the star again from the untouched archive images with [photutils](https://photutils.readthedocs.io). It finds and lines up the stars itself and picks its own comparison stars. It uses `planet-search` only to download pieces of the images and to know roughly where the star is.

| Measurement of LW-F2 | Average change over the event |
|---|---|
| This search | 2.07 +- 0.05% |
| Roman project's own star lists | 2.08 +- 0.08% |
| photutils, 2-pixel circle | 2.15 +- 0.09% |
| photutils, 3-pixel circle | 2.06 +- 0.10% |

All of these use the same images, so they check the measuring, not the camera. Images with a flagged pixel near the star were skipped, leaving 447 of 647 for the smaller circle and 311 for the larger.

To run it, first follow `HOW-TO-REPEAT.md` from this folder, then:

```
python -m pip install -r photutils-check/requirements.txt
python photutils-check/check.py LW-F2
```

It looks the star up by its number in `candidates.csv`. If the archive has reissued the images the numbers can change, so check the position.

## License

Programs: MIT, see `LICENSE`. Text and tables: CC BY 4.0. Images: NASA's Nancy Grace Roman Space Telescope, from the public archive at STScI.
