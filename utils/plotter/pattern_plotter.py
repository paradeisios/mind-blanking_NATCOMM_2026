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
    ]
    plot_names = ["DMN", "DAN", "VAN", "CNT", "LMB", "SM", "VIS"]

    return networks, plot_names


def load_order_file():
    order_fname = "/data/project/mb_monash/bids/derivatives/atlas/schaefer_2018/without_subcortical/tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.tsv"
    return pd.read_csv(order_fname, sep="\t")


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


# %%


def solo_plot():
    fit_events = []
    parcels = []
    gs = None
    plot_names = []
    for fit in fit_events:
        for parcel in parcels:
            for cluster in clusters:

                true_parcel = parcel + 19
                with open(
                    kmeans_dir
                    / f"parcel_{parcel}"
                    / f"gs_{gs}"
                    / f"fit_events_{fit}"
                    / f"kmeans_model_parcel_{parcel}_k_{cluster}_gs_{gs}_fit_events_{fit}.pkl",
                    "rb",
                ) as model:
                    kmeans = pickle.load(model)

                order_file = (
                    atlas_dir
                    / "with_subcortical"
                    / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks19Subcortical_dseg.tsv"
                )
                order = pd.read_csv(order_file, sep="\t")

                # create connectivity matrixes
                idx = np.where(np.tril(np.ones((true_parcel, true_parcel)), k=-1))
                patts = np.zeros((true_parcel, true_parcel, cluster))
                for i in range(cluster):
                    patts[:, :, i][idx] = kmeans.cluster_centers_[i, :]
                    patts[:, :, i] = patts[:, :, i] + patts[:, :, i].T

                # fix ordering
                new_order = []
                inds = {}
                curr = 0
                lims = {}
                for network in networks:
                    new = (
                        order["name"]
                        .loc[order["name"].str.contains(network)]
                        .index.values
                    )
                    new_order.append(new)
                    inds[network] = int(len(new) / 2) + curr
                    lims[network] = [curr, len(new) + curr]
                    curr += len(new)
                new_order = np.concatenate(new_order)
                cents = np.zeros_like(patts)
                for i in range(cluster):
                    cents[:, :, i] = patts[new_order, :, i][:, new_order]

                # stability_order = np.array(
                #     [np.std(cents[:, :, i]) for i in range(cents.shape[2])]
                # )

                # plot matrixes
                f, a = plt.subplots(1, cluster, figsize=(20, 5))

                for i in range(cluster):
                    sns.heatmap(
                        cents[:, :, i],
                        cmap="RdBu_r",
                        ax=a[i],
                        vmin=-1,
                        vmax=1,
                        square=True,
                        cbar=False,
                    )
                    a[i].set_yticks(list(inds.values()), plot_names)
                    a[i].set_xticks(list(inds.values()), plot_names)

                    a[i].tick_params(axis="both", which="major", labelsize=10)

                    a[i].set_xticklabels(a[i].get_xticklabels(), rotation=45)
                    a[i].set_yticklabels(a[i].get_yticklabels(), rotation=15)

                    # add square boxes to track networks
                    for network in lims.keys():
                        a[i].hlines(
                            lims[network][0],
                            lims[network][0],
                            lims[network][1],
                            color="k",
                            linewidth=2,
                        )
                        a[i].hlines(
                            lims[network][1],
                            lims[network][0],
                            lims[network][1],
                            color="k",
                            linewidth=2,
                        )
                        a[i].vlines(
                            lims[network][0],
                            lims[network][0],
                            lims[network][1],
                            color="k",
                            linewidth=2,
                        )
                        a[i].vlines(
                            lims[network][1],
                            lims[network][0],
                            lims[network][1],
                            color="k",
                            linewidth=2,
                        )

                f.suptitle(
                    f"Parcel={parcel}, k={cluster}, fit events = {fit}", fontsize=20
                )
                f.tight_layout()
                f.savefig(
                    kmeans_dir
                    / f"parcel_{parcel}"
                    / f"gs_{gs}"
                    / f"fit_events_{fit}"
                    / f"patterns_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit_events_{fit}.png",
                    dpi=300,
                )


# %%


def plot_patterns(mat):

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

            tmp_ax.set_xticks(list(inds.values()), plot_names)
            tmp_ax.tick_params(axis="both", which="major", labelsize=7)
            tmp_ax.set_xticklabels(tmp_ax.get_xticklabels(), rotation=55)
            tmp_ax.xaxis.tick_top()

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

    tmp_ax.set_xlabel("N clusters")
    tmp_ax.set_ylabel("Correlation variance")

    fig.suptitle(
        f"Parcel = {parcel}, Fit events = {fit}, Clustering method =  {metric_name}"
    )
