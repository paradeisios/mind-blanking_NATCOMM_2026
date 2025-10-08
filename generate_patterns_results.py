# %%
from pathlib import Path
import itertools

from nilearn import plotting
import pandas as pd
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl

from utils.io import *
from utils.distance_plotter import *
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "atlas"
    / "schaefer_2018"
    / "with_subcortical"
)
pattern_dir = (
    bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "patterns"
)
kmeans_dir = (
    bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "kmeans"
)
figure_dir = bids_dir / "derivatives" / "archive" / "figures" / "patterns"

figure_dir.mkdir(parents=True, exist_ok=True)

# %%
parcel = 100
fit = False
gs = False
metric = "manhattan"
cluster = 5
atlas = list(atlas_dir.glob(f"*{parcel}Parcels7Networks19Subcortical_dseg.nii.gz"))[0]

# %%
cut_coords = plotting.find_parcellation_cut_coords(atlas)

# %%
kmeans_file = (
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
)

mat = sio.loadmat(kmeans_file, simplify_cells=True)
data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit)

# %%
labels_df = pd.DataFrame(
    {
        "subject_ID": data_dict["subj_pointer"],
        "labels": mat["sorted_labels"],
    }
)

label_counts = (
    labels_df.groupby(["subject_ID", "labels"]).size().reset_index(name="count")
)
total_counts = label_counts.groupby(["subject_ID"])["count"].transform("sum")
label_counts["proportion"] = label_counts["count"] / total_counts
label_proportions = label_counts[["subject_ID", "labels", "proportion"]]

label_proportions.to_csv(
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"proprtions_metric_{metric}_cluster_{cluster}.csv"
)


# %%
f, a = plt.subplots(1, cluster, figsize=(15, 3))

for k in range(cluster):

    pattern_matrix = vector_to_matrix(
        mat["sorted_centers"][k], parcel=parcel, subcortical=19
    )
    order = load_order_file(atlas_dir, parcel, add_subcortical=True)
    ordered_pattern, lims, inds, plot_names = reorder_patterns(pattern_matrix, order)

    heatmap = sns.heatmap(
        ordered_pattern,
        ax=a[k],
        cmap="turbo",
        vmin=-0.6,
        vmax=0.6,
        cbar_kws={"location": "left", "pad": 0.03},
        square=True,
        mask=np.tril(np.ones_like(ordered_pattern, dtype=bool)),
    )
    # COLORBAR SPECIFICATION
    cbar = heatmap.collections[0].colorbar
    if k != 0:
        cbar.ax.set_visible(False)
    else:
        cbar.set_ticks([-0.6, 0, 0.6])
        cbar.ax.tick_params(labelsize=18)

    # XY TICKS AND TICKLABELS
    a[k].set_yticks([])
    a[k].xaxis.tick_top()
    a[k].set_xticks([int((x[0] + x[1]) / 2) for x in lims.values()])
    a[k].set_xticklabels(plot_names, fontsize=12, rotation=45)

    # ENCIRCLE THE NETWORKS
    for network in lims.keys():

        print()
        a[k].hlines(
            y=lims[network][0],
            xmin=lims[network][0],
            xmax=lims[network][1],
            color="black",
            linewidth=3,
        )
        a[k].vlines(
            x=lims[network][1],
            ymin=lims[network][0],
            ymax=lims[network][1],
            color="black",
            linewidth=3,
        )
        # curr += len(mat["net_order"][network])


f.tight_layout()

fig_out_name = figure_dir / f"figure_main-matrix.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%

new_cut_coords = reorder_cut_coords(
    cut_coords, atlas_order=order, network_order=lims.keys()
)

f, a = plt.subplots(1, cluster, figsize=(15, 3))

for k in range(cluster):

    pattern_matrix = vector_to_matrix(
        mat["sorted_centers"][k], parcel=parcel, subcortical=19
    )
    order = load_order_file(atlas_dir, parcel, add_subcortical=True)
    ordered_pattern, lims, inds, plot_names = reorder_patterns(pattern_matrix, order)

    plotting.plot_connectome(
        adjacency_matrix=ordered_pattern,
        node_coords=new_cut_coords,
        edge_cmap="turbo",
        node_color="black",
        node_size=10,
        edge_vmin=-0.6,
        edge_vmax=0.6,
        edge_threshold=0.3,
        display_mode="z",
        alpha=0.7,
        edge_kwargs={"linewidth": 0.5, "alpha": 1},
        axes=a[k],
    )
fig_out_name = figure_dir / f"figure_main-brain.svg"
f.savefig(fig_out_name, format="svg", dpi=300)


# %%
f, a = plt.subplots(figsize=(5, 4))

plot_dict = {
    "data": label_proportions,
    "x": "labels",
    "y": "proportion",
    "order": list(range(5)),
}


sns.violinplot(
    **plot_dict,
    fill=None,
    inner=None,
    linewidth=2,
    cut=0,
    legend=False,
    ax=a,
)

sns.stripplot(
    **plot_dict,
    color="blue",
    jitter=0.3,
    size=10,
    alpha=0.2,
    ax=a,
)

sns.pointplot(
    **plot_dict,
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    ax=a,
)

a.set_xlabel("")
a.set_ylabel("Pattern frequency", size=18)
a.set_yticks([0, 0.2, 0.4, 0.6])
a.set_ylim(0, 0.75)
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)
a.set_xticklabels([f"P{x+1}" for x in range(cluster)], fontsize=16)
a.tick_params(axis="y", which="major", labelsize=18)

f.tight_layout()

fig_out_name = figure_dir / f"figure_main-brain_proportions.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
combinations = list(itertools.product(metrics, [100], gs_opt, fit_opt))
combinations = [
    ("manhattan", 100, "no", "no"),
    ("manhattan", 100, "no", "yes"),
    ("manhattan", 100, "yes", "no"),
    ("manhattan", 100, "yes", "yes"),
    ("cosine", 100, "no", "no"),
    ("cosine", 100, "no", "yes"),
    ("cosine", 100, "yes", "no"),
    ("cosine", 100, "yes", "yes"),
    ("euclidean", 100, "no", "no"),
    ("euclidean", 100, "no", "yes"),
    ("euclidean", 100, "yes", "no"),
    ("euclidean", 100, "yes", "yes"),
]
# %%
for ii, (metric, parcel, gs, fit) in enumerate(combinations):

    fit = True if fit == "yes" else False
    gs = True if gs == "yes" else False

    print(ii, metric, parcel, gs, fit)

    ipvc_vals = []
    center_vals = []
    distance_vals = []

    f = plt.figure(figsize=(14, 14))

    # create the axis
    gs_fig = f.add_gridspec(2, 1, hspace=0.08, height_ratios=[7, 2])
    gs0 = gs_fig[0].subgridspec(6, 9, wspace=0.05, hspace=0.05)
    gs1 = gs_fig[1].subgridspec(1, 3, wspace=0.1, hspace=0.1)
    patt_ax = gs0.subplots()
    desc_ax = gs1.subplots()

    for jj, cluster in enumerate(range(3, 9)):

        # load kmeans file
        kmeans_file = (
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
        )

        mat = sio.loadmat(kmeans_file, simplify_cells=True)
        data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit)
        # create labels dataframe
        labels_df = pd.DataFrame(
            {
                "subject_ID": data_dict["subj_pointer"],
                "labels": mat["sorted_labels"],
            }
        )

        label_counts = (
            labels_df.groupby(["subject_ID", "labels"]).size().reset_index(name="count")
        )
        total_counts = label_counts.groupby(["subject_ID"])["count"].transform("sum")
        label_counts["proportion"] = label_counts["count"] / total_counts
        label_proportions = label_counts[["subject_ID", "labels", "proportion"]]

        label_proportions.to_csv(
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"proprtions_metric_{metric}_cluster_{cluster}.csv"
        )

        plot_dict = {
            "data": label_proportions,
            "x": "labels",
            "y": "proportion",
            "order": list(range(cluster)),
        }

        cor, var = IPVC(mat)
        ipvc_vals.append(var)

        center_vals.append(mat["sorted_centers"])

        for k in range(cluster):

            pattern_matrix = vector_to_matrix(
                mat["sorted_centers"][k], parcel=parcel, subcortical=19
            )
            order = load_order_file(atlas_dir, parcel, add_subcortical=True)
            ordered_pattern, lims, inds, plot_names = reorder_patterns(
                pattern_matrix, order
            )

            heatmap = sns.heatmap(
                ordered_pattern,
                ax=patt_ax[jj, k],
                square=True,
                cmap="turbo",
                vmin=-0.6,
                vmax=0.6,
                cbar=False,
            )
        sns.boxplot(ax=patt_ax[jj, k + 1], **plot_dict, width=0.6)

    for patt_ax in patt_ax.flatten():
        # XY TICKS AND TICKLABELS
        patt_ax.set_yticks([])
        patt_ax.set_xticks([])
        patt_ax.axis("off")

    cbar_ax = f.add_axes([0.475, 0.79, 0.08, 0.02])
    norm = mpl.colors.Normalize(vmin=-0.5, vmax=0.5)
    cbar = f.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap="turbo"),
        cax=cbar_ax,
        orientation="horizontal",
    )
    cbar.set_label("Coherence")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")

    distance_arr = estimate_distance(
        k_clusters=5, k=1, center_vals=center_vals, metric=metric
    )
    sns.heatmap(
        distance_arr,
        ax=desc_ax[0],
        cmap="turbo",
        cbar_kws={"shrink": 0.8, "location": "left", "format": "{x:.0e}", "pad": 0.12},
    )
    desc_ax[0].tick_params(axis="both", labelsize=12)  # Set tick label size
    desc_ax[0].set_title("Distance from P1, k=5", fontsize=16)
    desc_ax[0].set_xticks(np.arange(0.5, 8.5))
    desc_ax[0].set_xticklabels(np.arange(1, 9), fontsize=16)
    desc_ax[0].set_yticks(np.arange(0.5, 6.5))
    desc_ax[0].set_yticklabels(np.arange(3, 9), fontsize=16)

    distance_arr = estimate_distance(
        k_clusters=5, k=5, center_vals=center_vals, metric=metric
    )
    sns.heatmap(
        distance_arr,
        ax=desc_ax[1],
        cmap="turbo",
        cbar_kws={"shrink": 0.8, "location": "left", "format": "{x:.0e}", "pad": 0.12},
    )
    desc_ax[1].tick_params(axis="both", labelsize=12)  # Set tick label size
    desc_ax[1].set_title("Distance from P5, k=5", fontsize=16)
    desc_ax[1].set_xticks(np.arange(0.5, 8.5))
    desc_ax[1].set_xticklabels(np.arange(1, 9), fontsize=16)
    desc_ax[1].set_yticks(np.arange(0.5, 6.5))
    desc_ax[1].set_yticklabels(np.arange(3, 9), fontsize=16)

    sns.lineplot(x=np.arange(3, 9), y=ipvc_vals, ax=desc_ax[2])
    desc_ax[2].set_ylabel("IPVC", size=16)
    desc_ax[2].set_xlabel("Pattern", size=16)
    desc_ax[2].set_yticks([])
    desc_ax[2].set_xticks(np.arange(3, 9))
    desc_ax[2].set_xticklabels(np.arange(3, 9), fontsize=16)

    f.suptitle(
        f"Metric: {metric.capitalize()}, Parcel: {parcel}, Regress task: {fit}, Regress GS: {gs}",
        y=0.92,
        size=22,
    )
    # f.tight_layout()

    # fig_out_name = figure_dir / f"sfigure_patterns_metric-{metric}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.svg"
    # f.savefig(fig_out_name, format="svg", dpi=300)

    fig_out_name = figure_dir / f"sfigure_{ii+6:02d}.png"
    f.savefig(fig_out_name, format="png", dpi=300)

    fig_out_name = figure_dir / f"sfigure_{ii+6:02d}.pdf"
    f.savefig(fig_out_name, format="pdf", dpi=300)

    fig_out_name = figure_dir / f"sfigure_{ii+6:02d}.svg"
    f.savefig(fig_out_name, format="svg", dpi=300)

    plt.close(f)

# %%
f, a = plt.subplots()
pattern_matrix = vector_to_matrix(
    data_dict["patterns"][115], parcel=parcel, subcortical=19
)
order = load_order_file(atlas_dir, parcel, add_subcortical=True)
ordered_pattern, lims, inds, plot_names = reorder_patterns(pattern_matrix, order)
heatmap = sns.heatmap(
    ordered_pattern,
    ax=a,
    cmap="turbo",
    vmin=-1,
    vmax=1,
    cbar=False,
    square=True,
)
a.set_xticks([])
a.set_yticks([])

# %%
f, a = plt.subplots()
sns.heatmap(data_dict["patterns"].T, ax=a, cmap="turbo", vmin=-1, vmax=1, cbar=False)

a.set_xticks([])
a.set_yticks([])
a.set_ylabel("ROI-to-ROI phase coherence")
a.set_xlabel("TR across all participants")
# %%
# %%
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Create dataset with 4 blobs
X, y_true = make_blobs(n_samples=400, centers=5, cluster_std=1.0, random_state=42)

# Apply K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Plot the results
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap="viridis", s=50, alpha=0.6)
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c="red",
    s=200,
    marker="X",
    label="Centers",
)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
