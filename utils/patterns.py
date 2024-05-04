from scipy import signal
import numpy as np


def bp_filter(sig, fmin, fmax, TR, order):

    fnyq = 1 / (2 * TR)
    wn = np.array([fmin / fnyq, fmax / fnyq])
    [b, a] = signal.butter(order, wn, btype="band")
    return signal.lfilter(b, a, sig, axis=1)


def adif(phi1, phi2):
    import numpy as np

    if abs(phi2 - phi1) > np.pi:
        return 2 * np.pi - abs(phi2 - phi1)
    else:
        return abs(phi2 - phi1)


def change_width(ax, new_value):
    for patch in ax.patches:
        current_width = patch.get_width()
        diff = current_width - new_value
        # we change the bar width
        patch.set_width(new_value)
        # we recenter the bar
        patch.set_x(patch.get_x() + diff * 0.5)
