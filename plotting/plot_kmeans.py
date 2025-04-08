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


# %%
ipvc_vals = []
center_vals = []
distance_vals = []

f = plt.figure(figsize=(14, 14))

# gridspec contains 8 rows (6 for clusters and 2 for descriptives)
# gridspec contains 7 columns (6 for clusters and 1 for distribution)
grid = GridSpec(8, 8, figure=f, wspace=0.01, hspace=0.01)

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
        tmp_ax = f.add_subplot(grid[ii, k])
        plot_patt = vector_to_matrix(mat["centers"][k], parcel=parcel)
        heatmap = sns.heatmap(
            plot_patt,
            ax=tmp_ax,
            cmap="turbo",
            vmin=-0.5,
            vmax=0.5,
            cbar_kws={"location": "left", "shrink":.8},
            square=True,
        )
        # COLORBAR SPECIFICATION
        cbar = heatmap.collections[0].colorbar
        if k != 0:
            cbar.ax.set_visible(False)
        else:
            cbar.set_ticks([-0.4, 0, 0.4])
            cbar.ax.tick_params(labelsize=18)

        # XY TICKS AND TICKLABELS
        tmp_ax.set_yticks([])
        tmp_ax.set_xticks([])
    
# # plot distance matrices
tmp_ax = f.add_subplot(grid[6:-1, 0:2])
distance_arr = estimate_distance(k_clusters=4, k=1, center_vals=center_vals, metric=metric)
sns.heatmap(distance_arr,ax=tmp_ax,cmap="turbo", cbar_kws={"location": "left", "shrink":.8})
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=18)


tmp_ax = f.add_subplot(grid[6:-1, 2:4])
distance_arr = estimate_distance(k_clusters=4, k=4, center_vals=center_vals, metric=metric)
sns.heatmap(distance_arr,ax=tmp_ax,cmap="turbo", cbar_kws={"location": "left", "shrink":.8})
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=18)

# # plot IPVC
tmp_ax = f.add_subplot(grid[6:7, 5:8])

sns.lineplot(x=np.arange(3,9),y=ipvc_vals,ax=tmp_ax)
tmp_ax.set_ylabel("IPVC", size=16)
tmp_ax.set_xlabel("Pattern", size=16)
tmp_ax.set_yticks([])
tmp_ax.set_xticks(np.arange(3,9))
tmp_ax.set_xticklabels(np.arange(3,9), fontsize=16)

# %%
