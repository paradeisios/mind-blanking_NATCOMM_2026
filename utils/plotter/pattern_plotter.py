# %%
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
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
plot_names = ["DMN", "DAttn", "VAttn", "Contr", "Limb", "SM", "Vis", "SubCort"]

# %%
parcels = [100]
clusters = [3, 4, 5, 6, 7]

gs = False
fit_events = [True, False]
# %%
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
                    order["name"].loc[order["name"].str.contains(network)].index.values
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

            f.suptitle(f"Parcel={parcel}, k={cluster}, fit events = {fit}", fontsize=20)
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
for fit in fit_events:
    for parcel in parcels:
        f, a = plt.subplots(len(clusters), figsize=(20, 15))
        for ii, cluster in enumerate(clusters):
            img_file = (
                kmeans_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"patterns_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit_events_{fit}.png"
            )
            img = mpimg.imread(img_file)
            a[ii].imshow(img)
            a[ii].set_title(f"Cluster {cluster}")
            a[ii].axis("off")
        f.suptitle(f"Parcellation {parcel}", fontsize=15)
    f.tight_layout()
    f.savefig(
        kmeans_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"all_patterns_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png",
        dpi=300,
    )
# %%
