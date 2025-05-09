# %%
from pathlib import Path
import itertools

from nilearn import plotting
import pandas as pd
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import nibabel as nb

from utils.io import *
from utils.distance_plotter import *
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "archive" / "atlas" / "schaefer_2018" / "with_subcortical"
pattern_dir = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "archive" /"analysis" / "with_subcortical" / "kmeans"
figure_dir = bids_dir/ "derivatives" / "archive" / "figures" / "patterns"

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
data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit, rest=True)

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

    pattern_matrix = vector_to_matrix(mat["sorted_centers"][k], parcel = parcel, subcortical=19)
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
    a[k].set_xticks([int((x[0]+x[1])/2) for x in lims.values()])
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

# fig_out_name = KMEANS_FIG_DIR / f"figure_{kmeans_template}_main-matrix.svg"
# f.savefig(fig_out_name, format="svg", dpi=300)

# %%

new_cut_coords = reorder_cut_coords(cut_coords, atlas_order = order, network_order = lims.keys())

f, a = plt.subplots(1, cluster, figsize=(15, 3))

for k in range(cluster):
    
    pattern_matrix = vector_to_matrix(mat["sorted_centers"][k], parcel = parcel, subcortical=19)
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
        edge_threshold="80%",
        display_mode="z",
        alpha=0.7,
        edge_kwargs={"linewidth": 0.5, "alpha": 1},
        axes=a[k],
    )
# fig_out_name = KMEANS_FIG_DIR / f"figure_{kmeans_template}_main-brain.svg"
# f.savefig(fig_out_name, format="svg", dpi=300)


# %%
f, a = plt.subplots(figsize=(7, 5))
sns.pointplot(
    data=label_proportions.replace(22, 4),
    x="run_ID",
    y="proportion",
    hue="labels",
    palette="colorblind",
)
a.set_xlabel("Run", fontsize=14)
a.set_ylabel("Proportion", fontsize=14)
a.tick_params(axis="both", which="major", labelsize=13)
a.legend(
    title="Pattern", loc="upper left", prop={"size": 13}, ncol=5, title_fontsize=13
)
a.set_ylim([0.1, 0.5])
# %%
parcels = [100]
combinations = list(itertools.product(metrics, parcels, gs_opt, fit_opt))

# %%
indx = 5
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
        data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit, rest=True)

        labels_df = pd.DataFrame(
            {
                "subject_ID": data_dict["subj_pointer"],
                "labels": mat["sorted_labels"],
            }
        )

        label_counts = (
            labels_df.groupby(["subject_ID", "labels"]).size().reset_index(name="count")
        )
        total_counts = label_counts.groupby(
            [
                "subject_ID",
            ]
        )[
            "count"
        ].transform("sum")
        label_counts["proportion"] = label_counts["count"] / total_counts
        label_proportions = label_counts[["subject_ID", "labels", "proportion"]]

        label_proportions.to_csv(
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"proprtions_metric_{metric}_cluster_{cluster}.csv"
        )

        for jj in range(cluster):

            tmp_ax = f.add_subplot(grid[ii, jj])

            patterns = mat["sorted_centers"][jj]
            patterns_matrix = vector_to_matrix(patterns, parcel, add_subcortical=True)

            order = load_order_file(atlas_dir, parcel, add_subcortical=True)

            ordered_pattern, lims, inds, plot_names = reorder_patterns(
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

            if (ii == 0) and (jj == 0):
                tmp_ax.annotate(
                    "a",
                    xy=(-0.2, 1),
                    xycoords="axes fraction",
                    annotation_clip=False,
                    size="xx-large",
                    fontweight="bold",
                )

        tmp_ax = f.add_subplot(grid[ii, jj + 1])
        sns.violinplot(data=label_proportions, x="labels", y="proportion", ax=tmp_ax)
        tmp_ax.set_xticklabels(label_proportions["labels"].unique() + 1)
        tmp_ax.set_xlabel("")
        tmp_ax.set_ylabel("")
        tmp_ax.set_yticks([])
        tmp_ax.set_title("Proportion")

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

    sns.heatmap(
        distance_from_5_0,
        ax=tmp_ax,
        cmap="turbo",
        cbar_kws={"orientation": "horizontal"},
    )
    cbar = tmp_ax.collections[0].colorbar
    cbar_position = cbar.ax.get_position()
    left, bottom, width, height = cbar_position.bounds
    new_bottom = bottom - 0.01
    new_width = width * 0.5
    new_height = height * 0.5
    cbar.ax.set_position([left, new_bottom, width, height])

    tmp_ax.set_ylabel("Number of k clusters")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=1")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    yticks = tmp_ax.get_yticks()
    new_yticks = yticks + 3
    tmp_ax.set_yticklabels([str(int(label)) for label in new_yticks])

    tmp_ax.annotate(
        "b",
        xy=(-0.05, 1.05),
        xycoords="axes fraction",
        annotation_clip=False,
        size="xx-large",
        fontweight="bold",
    )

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
    sns.heatmap(
        distance_from_5_5,
        ax=tmp_ax,
        cmap="turbo",
        cbar_kws={"orientation": "horizontal"},
    )
    cbar = tmp_ax.collections[0].colorbar
    cbar_position = cbar.ax.get_position()
    left, bottom, width, height = cbar_position.bounds
    new_bottom = bottom - 0.01
    new_width = width * 0.5
    new_height = height * 0.5
    cbar.ax.set_position([left, new_bottom, width, height])

    tmp_ax.set_ylabel("")
    tmp_ax.set_xlabel("")
    tmp_ax.set_title("k=5,pattern=5")
    xticks = tmp_ax.get_xticks()
    new_xticks = xticks + 1
    tmp_ax.set_xticklabels([str(int(label)) for label in new_xticks])
    tmp_ax.set_yticks([])

    tmp_ax = f.add_subplot(grid[-2:-1, 5:])
    ipvc_dict = estimate_IPVC_per_cluster(
        kmeans_dir, parcel, gs, fit, cluster, metric, clusters
    )
    ipvc = [ipvc_dict[x]["ipvc"] for x in ipvc_dict.keys()]

    sns.lineplot(x=clusters, y=ipvc, ax=tmp_ax)
    tmp_ax.set_yticks([])
    tmp_ax.set_xlabel("N clusters")
    tmp_ax.set_ylabel("IPVC")
    tmp_ax.annotate(
        "c",
        xy=(-0.05, 1),
        xycoords="axes fraction",
        annotation_clip=False,
        size="xx-large",
        fontweight="bold",
    )

    f.suptitle(
        f"Metric: {metric}, Parcel: {parcel}, GS Removed: {gs}, Events Removed: {fit}"
    )

    out_dir = figure_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"
    out_dir.mkdir(exist_ok=True, parents=True)
    f.savefig(
        out_dir
        / f"metric-{metric}_parcel-{parcel}_gs-{gs}_fit-{fit}_pattern-figure.png",
        dpi=300,
    )

    f.savefig(figure_dir / f"chapter_4_sfig_{indx}.png", dpi=300)
    f.savefig(
        figure_dir / f"chapter_4_sfig_{indx}.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=300,
    )

    indx += 1
# %%
