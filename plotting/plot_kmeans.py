# %%
import sys

sys.path.append("../")

from pathlib import Path

import scipy.io as sio

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec
import seaborn as sns

from lib.constants import CONN_DIR, KMEANS_DIR, KMEANS_FIG_DIR, NETWORK_ABBRV
from lib.kmeans import *

# %%
KMEANS_FIG_DIR.mkdir(exist_ok=True, parents=True)

# %% MAIN PLOT
metric = "manhattan"
k_clusters = 5
task = "gonogo"
regress_gs = False
regress_task = False
parcel = 100

n_roi = parcel + 32

# %%
if task == "gonogo":
    kmeans_fname = (
        KMEANS_DIR
        / f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{task}_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-132.mat"
    )
else:
    kmeans_fname = (
        KMEANS_DIR
        / f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{task}_regressGS-{regress_gs}_nROI-132.mat"
    )

mat = sio.loadmat(kmeans_fname, simplify_cells=True)

# %% Create positions of XAXIS networks
curr = 0
net_names = []
net_pos = []
for network in mat["net_order"]:
    net_names.append(NETWORK_ABBRV[network])
    net_pos.append(len(mat["net_order"][network]) // 2 + curr)
    curr += len(mat["net_order"][network])

# %%
f, a = plt.subplots(1, k_clusters, figsize=(15, 3))

for k in range(k_clusters):
    plot_patt = vector_to_matrix(mat["centers"][k], parcel=parcel)
    heatmap = sns.heatmap(
        plot_patt,
        ax=a[k],
        cmap="turbo",
        vmin=-0.5,
        vmax=0.5,
        cbar_kws={"location": "left", "pad": 0.03},
        square=True,
        mask=np.tril(np.ones_like(plot_patt, dtype=bool)),
    )
    # COLORBAR SPECIFICATION
    cbar = heatmap.collections[0].colorbar
    if k != 0:
        cbar.ax.set_visible(False)
    else:
        cbar.set_ticks([-0.4, 0, 0.4])
        cbar.ax.tick_params(labelsize=18)

    # XY TICKS AND TICKLABELS
    a[k].set_yticks([])
    a[k].xaxis.tick_top()
    a[k].set_xticks(net_pos)
    a[k].set_xticklabels(net_names, fontsize=12, rotation=45)

    # ENCIRCLE THE NETWORKS
    curr = 0
    for network in mat["net_order"]:
        a[k].hlines(
            y=curr,
            xmin=curr,
            xmax=curr + len(mat["net_order"][network]),
            color="black",
            linewidth=3,
        )
        a[k].vlines(
            x=curr + len(mat["net_order"][network]),
            ymin=curr,
            ymax=curr + len(mat["net_order"][network]),
            color="black",
            linewidth=3,
        )
        curr += len(mat["net_order"][network])


f.tight_layout()
# %%
