# Candidate stellar flares in Roman Space Telescope images

The programs behind [10.5281/zenodo.25886363](https://doi.org/10.5281/zenodo.25886363) (version 2; the first version is [10.5281/zenodo.25856453](https://doi.org/10.5281/zenodo.25856453)): a search for short brightenings of faint stars in the 21-hour Roman watch of November 29-30, 2026 (program 1018, field 3, F146). The images are public. The brightness tables and outside checks are in the Zenodo record.

Seven candidates were found. Six had been posted earlier by other people, who are credited in `candidates.csv`. For one, **LW-F2** (Roman J052048.33-692819.2), no earlier post was found. All are candidates, not confirmed discoveries. Analysis and writing were done with Super Intelligence (SI) assistance.

| File | What |
|---|---|
| `HOW-TO-REPEAT.md` | how to repeat the search on one detector |
| `flare_search.py`, `rules.py` | the search, and the checks a find must pass |
| `image_check.py`, `long_check.py` | the image checks |
| `planet-search/` | downloads the images and measures the stars |
| `candidates.csv` | the seven candidates |
| `star-type/` | what kind of star LW-F2 is, and the corrected magnitudes |
| `light/LW-F2.csv` | brightness of LW-F2 in every image |
| `light/LW-F2-november-17.csv` | LW-F2 in the 7-hour watch of November 17, where it was steady (`star-type/november_17.py`) |
| `light/LW-F3.csv` | brightness of LW-F3 in every image |
| `lw-f3/` | LW-F3: where its extra light is, and whether its shape is a flare or a lens |
| `photutils-check/` | LW-F2 measured again with photutils |

## Changes on January 1, 2027

- **Magnitudes corrected.** The first version gave all seven magnitudes about 0.3 to 0.4 too faint, because only the light inside a small circle was counted. They now come from the Roman project's own star lists (AB magnitudes, 12 quiet images each). Positions, times and percent changes are unchanged.
- **The type of star behind LW-F2 was added** (`star-type/`).
- **The limits of the LW-F2 claim were spelled out** (below). No measurement was changed.

## What kind of star is LW-F2?

Most likely a small yellow giant in the Large Magellanic Cloud, about 160,000 light-years away. Roman had imaged it in all eight of its color filters for camera calibration (programs 1006 and 1041), and Hubble imaged it on August 23, 2003 near the star cluster NGC 1928.

- **Color and brightness:** V 20.59, I 19.66 and V-I 0.93 (Vega, Hubble). The giants of that galaxy at the same brightness have a middle V-I of 0.95, with a spread of 0.04.
- **Movement:** 0.44 thousandths of an arcsecond a year against its neighbors over 23 years. Single stars there scatter by about 0.18 in each direction, so this is small, though a little more than most. Most nearer stars would have moved further.
- **Rough size:** about 5,000 to 5,300 K, 5 to 6 times the width of the Sun and 20 times its light. This assumes the distance of that galaxy, a typical amount of dust, and metals at 40% of the Sun's.
- **What it means for the event:** at that distance the extra light up to the last image is about 6 x 10^36 erg in this filter alone, thousands of times the energy of the largest flares recorded on the Sun. That would be a very powerful flare. Another kind of brightening, or a flare on an unseen star in the same spot, cannot be ruled out.
- **Not known:** what it is made of. That needs a spectrum.

`star-type/star_type.py` repeats all of this.

To run it: `python star-type/star_type.py` from this folder.

## What could be wrong with LW-F2

- **The ending is missing.** The star was only about halfway back to normal when the images stopped, so a slow or irregular variable star is not ruled out.
- **It was seen once.** The star was steady for 6.9 hours on November 17, 2026, but something that repeats every few days could have been missed.
- **The energy is awkward.** Giants rarely flare: one study confirmed flares on only about 0.3% of the giants observed by the Kepler space telescope ([doi.org/10.1051/0004-6361/202039674](https://doi.org/10.1051/0004-6361/202039674)). That makes either the flare label or the distance less certain.
- **The distance is not measured.** It rests on color, brightness and small movement. No distance or speed has been measured.
- **It could be another star.** A fainter star hidden in the same spot could be the one that changed.
- **One filter.** There is no second color to show whether the extra light was bluer than the star, as flares usually are.
- **One camera.** Every way of measuring used the same images, so they check the measuring, not the camera.
- **Many stars were searched.** LW-F2 was picked from about 1.79 million star records, so some chance finds are expected. The search run backward in time is reassuring (1 find against 7 forward, and that one was a camera fault), but the numbers are small.

A spectrum would test the distance, and so the energy. A second event would help most with the rest.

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
