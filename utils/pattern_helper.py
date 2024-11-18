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


def ordering():
    networks = [
        "Default",
        "DorsAttn",
        "SalVentAttn",
        "Cont",
        "Limbic",
        "SomMot",
        "Vis",
        "Subcort",
    ]
    plot_names = ["DN", "DA", "VA", "CN", "LM", "SM", "VS", "SC"]

    return networks, plot_names


def reorder_patterns(patts, order):

    networks, plot_names = ordering()

    # fix ordering
    new_order = []
    inds = {}
    curr = 0
    lims = {}
    for network in networks:
        new = order["name"].loc[order["name"].str.contains(network)].index.values
        new_order.append(new)
        inds[network] = int(len(new) / 2) + curr
        lims[network] = [curr, len(new) + curr]
        curr += len(new)
    new_order = np.concatenate(new_order)
    new_patt = patts[new_order, :][:, new_order]

    return new_patt, lims, inds, plot_names
