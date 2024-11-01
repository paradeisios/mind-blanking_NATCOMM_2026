# %%
import os

os.chdir("..")

from utils.distance_metrics import *
from utils.kmeans_helper import *


import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec

import seaborn as sns

import pandas as pd
import numpy as np

import pickle

from pathlib import Path

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"


# %%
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


def load_order_file(atlas_dir, parcel, add_subcortical=True):

    atlas_fname = (
        atlas_dir
        / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
    )

    atlas_df = pd.read_csv(atlas_fname, sep="\t")

    if add_subcortical:
        subcort_atlas_fname = atlas_dir / "lut_cortsubcort.txt"
        column_names = ["index", "name", "a", "b", "c", "d"]

        subcort_df = pd.read_csv(
            subcort_atlas_fname, sep="\s+", header=None, names=column_names
        )
        subcort_df["index"] = subcort_df["index"] + parcel
        subcort_df["name"] = subcort_df["name"].apply(lambda x: "Subcort_" + x)

        atlas_df = pd.concat(
            [atlas_df[["name", "index"]], subcort_df[["name", "index"]]]
        )

    return atlas_df


def reorder_patters(patts):

    networks, plot_names = ordering()
    order = load_order_file()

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


def vector_to_matrix(patterns, parcel, add_subcortical=True):

    parcel += 19 if add_subcortical else parcel

    idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
    patts = np.zeros((parcel, parcel))
    patts[idx] = patterns
    patts = patts + patts.T

    return patts


# %%
def plot_patterns(mat, title):

    clusters = [int(x.split("_")[-1]) for x in mat.keys() if x.startswith("cluster")]
    fit = True if mat["fit"][0][0] else False
    parcel = mat["parcel"][0][0]
    metric_name = mat["metric_name"][0]

    fig = plt.figure(figsize=(14, 14))
    grid = GridSpec(len(clusters) + 2, max(clusters) + 1, figure=fig)

    # plot every cluster
    for ii, cluster in enumerate(clusters):

        for jj in range(cluster):

            # create tmp figure
            tmp_ax = fig.add_subplot(grid[ii, jj])

            # get data
            patterns = mat[f"cluster_{cluster}"][0][0][5]
            rate_df = pd.DataFrame(
                [
                    [row[0][0], row[1][0][0], row[2][0][0]]
                    for row in mat[f"cluster_{cluster}"][0][0][3]
                ],
                columns=["Subject", "Value", "Label"],
            )

            # create connectivity matrixes
            idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
            patts = np.zeros((parcel, parcel))
            patts[idx] = patterns[jj]
            patts = patts + patts.T

            new_patt, lims, inds, plot_names = reorder_patters(patts)

            sns.heatmap(
                new_patt,
                cmap="RdBu_r",
                vmin=-0.7,
                vmax=0.7,
                square=True,
                cbar=False,
                ax=tmp_ax,
            )

            tmp_ax.set_yticks([])
            tmp_ax.set_xticks([])
            # tmp_ax.set_xticks(list(inds.values()), plot_names)
            # tmp_ax.tick_params(axis="both", which="major", labelsize=7)
            # tmp_ax.set_xticklabels(tmp_ax.get_xticklabels(), rotation=55)
            # tmp_ax.xaxis.tick_top()

            if jj == 0:
                tmp_ax.set_ylabel(f"{cluster} patterns", size=11)

        tmp_ax = fig.add_subplot(grid[ii, jj + 1])
        sns.boxplot(data=rate_df, x="Label", y="Value", ax=tmp_ax, fill=None)
        tmp_ax.set_yticks([])
        tmp_ax.set_ylabel("Probability", size=11)
        tmp_ax.set_xlabel("")
        tmp_ax.spines["top"].set_visible(False)
        tmp_ax.spines["right"].set_visible(False)

    tmp_ax = fig.add_subplot(grid[ii + 1 : ii + 2, 0:2])
    distance_from_5_0 = estimate_pattern_distances(
        mat,
        metric_name,
    )
    sns.heatmap(distance_from_5_0, ax=tmp_ax, cmap="turbo")
    tmp_ax.set_ylabel("Number of k clusters")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=1")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    yticks = tmp_ax.get_yticks()
    new_yticks = yticks + 3
    tmp_ax.set_yticklabels([str(int(label)) for label in new_yticks])

    tmp_ax = fig.add_subplot(grid[ii + 1 : ii + 2, 2:4])
    distance_from_5_5 = estimate_pattern_distances(
        mat, metric_name, pattern_to_compare=4
    )
    sns.heatmap(distance_from_5_5, ax=tmp_ax, cmap="turbo")
    tmp_ax.set_ylabel("Number of k clusters")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=5")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    yticks = tmp_ax.get_yticks()
    new_yticks = yticks + 3
    tmp_ax.set_yticklabels([str(int(label)) for label in new_yticks])

    tmp_ax = fig.add_subplot(grid[ii + 1 : ii + 2, 5:])
    opt_cluster_df = calculate_per_cluster_var(mat)
    sns.lineplot(
        x="clusters",
        y="variance",
        data=opt_cluster_df,
        ax=tmp_ax,
    )
    tmp_ax.set_yticks([])
    tmp_ax.set_xlabel("N clusters")
    tmp_ax.set_ylabel("IPVC")

    fig.suptitle(title)


# # %%
# import numpy as np
# import nilearn.plotting as plotting
# from nilearn.datasets import fetch_atlas_schaefer_2018

# # Step 1: Load the Schaefer atlas
# atlas = fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, resolution_mm=2)
# labels = atlas.labels  # Get labels for the parcels
# coords = atlas.maps  # Coordinates of the regions


# for jj in range(cluster):

#     patterns = mat[f"cluster_{cluster}"][0][0][5]

#     idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
#     patts = np.zeros((parcel, parcel))
#     patts[idx] = patterns[jj]
#     patts = patts + patts.T

#     new_patt, lims, inds, plot_names = reorder_patters(patts)

#     plotting.plot_connectome(new_patt, coords, title="Connectome Plot")

# %%
