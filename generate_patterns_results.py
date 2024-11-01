# %%
from pathlib import Path
import itertools

import pandas as pd
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

from utils.distance_metrics import *
from utils.kmeans_helper import *
from utils.plotter.pattern_plotter import *
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018" / "with_subcortical"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"
figure_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "figures" / "patterns"
)
# %%
parcels = [100]
combinations = list(itertools.product(metrics, parcels, gs_opt, fit_opt))

# %%
for iter, (metric, parcel, gs, fit) in enumerate(combinations):

    fit = True if fit == "yes" else False
    gs = True if gs == "yes" else False

    f = plt.figure(figsize=(14, 14))
    grid = GridSpec(len(clusters) + 2, max(clusters) + 1, figure=f)

    for ii, cluster in enumerate(clusters):

        kmeans_file = (
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
        )

        mat = sio.loadmat(kmeans_file, simplify_cells=True)

        for jj in range(cluster):

            tmp_ax = f.add_subplot(grid[ii, jj])

            patterns = mat["sorted_centers"][jj]
            patterns_matrix = vector_to_matrix(patterns, parcel, add_subcortical=True)

            order = load_order_file(atlas_dir, parcel, add_subcortical=True)

            ordered_pattern, lims, inds, plot_names = reorder_patters(
                patterns_matrix, order
            )

            sns.heatmap(
                ordered_pattern,
                cmap="RdBu_r",
                vmin=-0.7,
                vmax=0.7,
                square=True,
                cbar=False,
                ax=tmp_ax,
            )

            tmp_ax.set_yticks([])
            tmp_ax.set_xticks([])

            if jj == 0:
                tmp_ax.set_ylabel(f"{cluster} patterns", size=11)

    tmp_ax = f.add_subplot(grid[-2:-1, 0:2])
    metric_func = get_kmeans_metric(metric, return_function=True)

    distance_from_5_0 = estimate_distance_from_pattern(
        kmeans_dir,
        parcel,
        gs,
        fit,
        clusters,
        metric,
        metric_func,
        cluster_base=5,
        origin=0,
    )

    sns.heatmap(distance_from_5_0, ax=tmp_ax, cmap="turbo", cbar=False)
    tmp_ax.set_ylabel("Number of k clusters")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=1")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    yticks = tmp_ax.get_yticks()
    new_yticks = yticks + 3
    tmp_ax.set_yticklabels([str(int(label)) for label in new_yticks])

    tmp_ax = f.add_subplot(grid[-2:-1, 2:4])
    distance_from_5_5 = estimate_distance_from_pattern(
        kmeans_dir,
        parcel,
        gs,
        fit,
        clusters,
        metric,
        metric_func,
        cluster_base=5,
        origin=4,
    )
    sns.heatmap(distance_from_5_5, ax=tmp_ax, cmap="turbo")
    tmp_ax.set_ylabel("")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=5")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    yticks = tmp_ax.get_yticks()
    new_yticks = yticks + 3
    tmp_ax.set_yticklabels([str(int(label)) for label in new_yticks])

    tmp_ax = f.add_subplot(grid[-2:-1, 5:])
    ipvc_dict = estimate_IPVC_per_cluster(
        kmeans_dir, parcel, gs, fit, cluster, metric, clusters
    )
    ipvc = [ipvc_dict[x]["ipvc"] for x in ipvc_dict.keys()]

    sns.lineplot(x=clusters, y=ipvc, ax=tmp_ax)
    tmp_ax.set_yticks([])
    tmp_ax.set_xlabel("N clusters")
    tmp_ax.set_ylabel("IPVC")

    f.suptitle(
        f"Metric: {metric}, Parcel: {parcel}, GS Removed: {gs}, Events Removed: {fit}"
    )

    out_dir = figure_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"
    out_dir.mkdir(exist_ok=True, parents=True)
    f.savefig(
        out_dir
        / f"metric-{metric}_parcel-{parcel}_gs-{gs}_fit={fit}_pattern-figure.png",
        dpi=300,
    )
# %%
