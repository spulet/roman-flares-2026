"""The checks a find must pass. Set on detectors 5, 10 and 15 only, then used unchanged on the other 15."""
import numpy as np
PASS = 8.
def good(x, cut=PASS, ex=1.25):
    short = x.fade_minutes < 5
    return ((x.strength > cut) & (x.images_up >= 3)                         # seen in at least three images in a row
            & x.small_circle_ratio.between(.75, 1.35)                       # both circle sizes agree
            & (x.without_best > np.where(short, .42, .6))                   # not resting on one image
            & (x.strength > ex * x.other_direction)                         # fast rise and slow fade fit better than the reverse
            & (x.chi < np.maximum(2., .12 * x.height_mag.abs() / x.noise))  # the shape fits; big flares may differ more
            & (x.before.abs() < 1.5) & (x.missing < .2))                    # normal just before
