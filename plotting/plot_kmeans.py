# %%
import sys

sys.path.append("../")

from pathlib import Path

import scipy.io as sio

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
import seaborn as sns
from nilearn import plotting

from lib.constants import *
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

# %% FIX CUT COORDS FOR CONNECTIVITY
#%%
atlas_img = (
    SCHAEFER_EXT_DIR
    / "MNIvolumetric"
    / f"Schaefer2018_{parcel}Parcels_7Networks_order_Tian_Subcortex_S2_3T_MNI152NLin2009cAsym_2mm.nii.gz"
)

cut_coords = plotting.find_parcellation_cut_coords(atlas_img)

atlas_order = load_network_order_file(
    atlas_dir=SCHAEFER_EXT_DIR, parcel=parcel, network_order=NETWORK_ORDER
)

# first create a new ordering based on what i want in network order
new_order = {}
for network in NETWORK_ORDER:
    net_indx = atlas_order.query("belongs == @network").index.values
    new_order[network] = net_indx

new_order_indx = np.concatenate(list(new_order.values()))

new_cut_coords = cut_coords[new_order_indx]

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

fig_out_name = KMEANS_FIG_DIR / "figure_kmeans-main-matrix.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
f, a = plt.subplots(1, k_clusters, figsize=(15, 3))

for k in range(k_clusters):
    plot_patt = vector_to_matrix(mat["centers"][k], parcel=parcel)
    plotting.plot_connectome(
        adjacency_matrix=plot_patt,
        node_coords=new_cut_coords,
        edge_cmap="turbo",
        node_color='black',      
        node_size=10,
        edge_vmin=-.5,
        edge_vmax=.5,
        edge_threshold="85%",
        display_mode="z",
        alpha=.7,
        edge_kwargs={"linewidth": .5, "alpha": 1},
        axes = a[k]
)
f.tight_layout()
fig_out_name = KMEANS_FIG_DIR / "figure_kmeans-main-brain.svg"
f.savefig(fig_out_name, format="svg", dpi=300)




#%%
ipvc_vals = []
center_vals = []
distance_vals = []

f = plt.figure(figsize=(14, 14))

gs = f.add_gridspec(2, 1, hspace=0.08, height_ratios=[7,2])

gs0 = gs[0].subgridspec(6, 8, wspace=0.05, hspace=0.05)
gs1 = gs[1].subgridspec(1, 3, wspace=0.1, hspace=0.1)
patt_ax = gs0.subplots()
desc_ax = gs1.subplots()


for ii, k_clusters in enumerate(range(3,9)):
    kmeans_fname = (
        KMEANS_DIR
        / f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{task}_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}.mat"
    )
    mat = sio.loadmat(kmeans_fname, simplify_cells=True)

    cor, var = IPVC(mat)
    ipvc_vals.append(var)

    center_vals.append(mat["centers"])

    for k in range(k_clusters):

        print(ii,k, k_clusters)
        plot_patt = vector_to_matrix(mat["centers"][k], parcel=parcel)

        if k != 0:
            heatmap = sns.heatmap(
                plot_patt,
                ax=patt_ax[ii,k],
                cmap="turbo",
                vmin=-0.5,
                vmax=0.5,
                cbar=False
            )
        else:
            heatmap = sns.heatmap(
                plot_patt,
                ax=patt_ax[ii,k],
                cmap="turbo",
                vmin=-0.5,
                vmax=0.5,
                cbar_kws={"location": "left", "shrink":.8},
            )            

for patt_ax in patt_ax.flatten():
    # XY TICKS AND TICKLABELS
    patt_ax.set_yticks([])
    patt_ax.set_xticks([])
    patt_ax.axis("off")

distance_arr = estimate_distance(k_clusters=4, k=1, center_vals=center_vals, metric=metric)
sns.heatmap(distance_arr,ax=desc_ax[0],cmap="turbo",  cbar_kws={"shrink":.8, "location": "left", "format":"{x:.0e}", "pad":.12})
desc_ax[0].tick_params(axis='both', labelsize=12)  # Set tick label size
desc_ax[0].set_title("Distance from P1, k=4", fontsize=16)
desc_ax[0].set_xticks(np.arange(.5,8.5))
desc_ax[0].set_xticklabels(np.arange(1,9), fontsize=16)
desc_ax[0].set_yticks(np.arange(.5,6.5))
desc_ax[0].set_yticklabels(np.arange(3,9), fontsize=16)

distance_arr = estimate_distance(k_clusters=4, k=3, center_vals=center_vals, metric=metric)
sns.heatmap(distance_arr,ax=desc_ax[1],cmap="turbo",  cbar_kws={"shrink":.8, "location": "left", "format":"{x:.0e}","pad":.12})
desc_ax[1].tick_params(axis='both', labelsize=12)  # Set tick label size
desc_ax[1].set_title("Distance from P4, k=3", fontsize=16)
desc_ax[1].set_xticks(np.arange(.5,8.5))
desc_ax[1].set_xticklabels(np.arange(1,9), fontsize=16)
desc_ax[1].set_yticks(np.arange(.5,6.5))
desc_ax[1].set_yticklabels(np.arange(3,9), fontsize=16)

sns.lineplot(x=np.arange(3,9),y=ipvc_vals,ax=desc_ax[2])
desc_ax[2].set_ylabel("IPVC", size=16)
desc_ax[2].set_xlabel("Pattern", size=16)
desc_ax[2].set_yticks([])
desc_ax[2].set_xticks(np.arange(3,9))
desc_ax[2].set_xticklabels(np.arange(3,9), fontsize=16)

fig_out_name = KMEANS_FIG_DIR / f"figure_kmeans-_metric-{metric}_task-{task}_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}.svg"
f.savefig(fig_out_name, format="svg", dpi=300)
# %%
