# %%
from pathlib import Path
import itertools

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
from matplotlib import image as mpimg
import seaborn as sns
import mne
import pyreadr

from utils.lists.list_sw_metrics import sw_metrics
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_lags import lags

# %%
montage = mne.channels.read_custom_montage(
    "/data/project/mb_monash/raw/BrainCap_MR/BrainCap MR 64 Channel/BC-MR-64.bvef"
)

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
cca_dir = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "cca"
figure_dir = bids_dir / "derivatives" / "archive" / "figures" / "cca"

figure_dir.mkdir(parents=True, exist_ok=True)
# %%
combinations = list(
    itertools.product(sw_metrics, metrics, clusters, parcels, gs_opt, fit_opt, lags)
)

# %%
for iteration, (sw_metric, metric, cluster, parcel, gs, fit, lag) in enumerate(
    combinations
):

    gs = True if gs == "yes" else False
    fit = True if fit == "yes" else False

    print(iteration, len(combinations), sw_metric, metric, cluster, parcel, gs, fit)

    cca_fname = (
        cca_dir
        / "results"
        / f"results-rcc_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_10s.RData"
    )

    cca_dict = pyreadr.read_r(cca_fname)
    ch_names = [x.split("_")[1] for x in cca_dict["rcc.X.loadings"].index]
    ch_names = ["Fp1" if n == "FP1" else "Fpz" if n == "FPz" else n for n in ch_names]

    f, a = plt.subplots(cluster, 3, figsize=(6, 10))

    for ii in range(cluster):

        sw_metric_loadings = cca_dict["rcc.X.loadings"][ii].values
        patt_distance_loadings = cca_dict["rcc.Y.loadings"][ii].values
        comp_permutations = cca_dict["rcc.correlations.perms"][ii].values
        comp_correlation = cca_dict["rcc.correlations"]["rcc.correlations"][ii]
        comp_significance = cca_dict["rcc.correlations.pvals"][
            "rcc.correlations.pvals"
        ][ii]

        heatmap = sns.heatmap(
            patt_distance_loadings.reshape(-1, 1),
            cmap="RdBu_r",
            ax=a[ii, 0],
            vmax=1,
            vmin=-1,
            cbar_kws={"ticks": [-1, 0, 1], "shrink": 0.7},
        )
        cbar = heatmap.collections[
            0
        ].colorbar  # Directly access the colorbar associated with the heatmap
        cbar.ax.tick_params(labelsize=12)  # Set tick font size
        a[ii, 0].set_xlabel("")
        a[ii, 0].set_xticks([])

        if cluster <= 6:
            a[ii, 0].set_yticklabels(
                [f"P{x+1}" for x in range(cluster)], rotation=0, fontsize=14
            )
        else:
            yticks = a[ii, 0].get_yticks()
            ytick_labels = [f"P{int(x)+1}" for x in yticks]
            a[ii, 0].set_yticklabels(ytick_labels, rotation=0, fontsize=14)

        info = mne.create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
        info.set_montage(montage)
        mne.viz.plot_topomap(
            sw_metric_loadings,
            info,
            axes=a[ii, 1],
            show=False,
            vlim=(-1, 1),
            cmap="RdBu_r",
        )

        sns.histplot(x=comp_permutations, color="grey", ax=a[ii, 2])
        color = "red" if comp_significance < 0.05 else "black"
        a[ii, 2].axvline(x=comp_correlation, color=color, linestyle="--", linewidth=2)
        a[ii, 2].set_ylabel("")
        a[ii, 2].tick_params(axis="x", labelsize=12)
        a[ii, 2].set_yticks([])
        a[ii, 2].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))

        if ii == 0:
            a[ii, 0].set_title("Pattern CC", fontsize=14)
            a[ii, 1].set_title(f"SW CC", fontsize=14)
            a[ii, 2].set_title(f"Empirical Distribution", fontsize=14)

        if ii == cluster - 1:
            a[ii, 2].set_xlabel(
                r"Corr(CC$_{\text{SW}}$, CC$_{\text{Distance}}$)", fontsize=14
            )

    f.suptitle(
        f"SW={sw_metric.capitalize()}, Metric={metric.capitalize()}, Fit={fit}, GS={gs} ",
        fontsize=14,
    )
    f.tight_layout()

    # f.savefig(
    #     figure_dir
    #     / f"cca_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.svg",
    #     dpi=300,
    # )

    f.savefig(
        figure_dir
        / f"cca_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.png",
        dpi=300,
    )

    plt.close(f)

# %%
# gs = True
# fit = True
# parcel = 100
# metric = "manhattan"
# cluster = 5
# x = 25

# img_list = list(
#     figure_dir.glob(
#         f"cca_sw-metric-*_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.png"
#     )
# )

# # Load images
# images = [Image.open(path) for path in img_list]

# # Plot images side by side
# f, a = plt.subplots(1, len(images), figsize=(12, 5))
# f.subplots_adjust(wspace=0.01)

# for ax, img in zip(a, images):
#     ax.imshow(img)
#     ax.axis("off")  # Hide axes

# f.savefig(
#     figure_dir / f"sfigure_{x}.png",
#     dpi=300,
# )

# f.savefig(figure_dir / f"sfigure_{x}.pdf", dpi=300, format="pdf")

# f.savefig(figure_dir / f"sfigure_{x}.svg", dpi=300, format="svg")

# %%
def plot_cca(cca_dict, axes, cluster, ch_names, info, sw_metric, show_ylabels=True):
    for ii in range(cluster):
        sw_metric_loadings = cca_dict["rcc.X.loadings"][ii].values
        patt_distance_loadings = cca_dict["rcc.Y.loadings"][ii].values
        comp_permutations = cca_dict["rcc.correlations.perms"][ii].values
        comp_correlation = cca_dict["rcc.correlations"]["rcc.correlations"][ii]
        comp_significance = cca_dict["rcc.correlations.pvals"]["rcc.correlations.pvals"][ii]

        heatmap = sns.heatmap(
            patt_distance_loadings.reshape(-1, 1),
            cmap="RdBu_r", ax=axes[ii, 0], vmax=1, vmin=-1,
            cbar_kws={"ticks": [-1, 0, 1], "shrink": 0.7},
            rasterized=True,  # keeps the heatmap cells from bloating the vector file
        )
        heatmap.collections[0].colorbar.ax.tick_params(labelsize=14)
        axes[ii, 0].set_xlabel("")
        axes[ii, 0].set_xticks([])
        axes[ii, 0].set_yticklabels(
            [f"P{int(y)+1}" for y in axes[ii, 0].get_yticks()], rotation=0, fontsize=16
        )

        mne.viz.plot_topomap(
            sw_metric_loadings, info, axes=axes[ii, 1],
            show=False, vlim=(-1, 1), cmap="RdBu_r",
        )

        sns.histplot(x=comp_permutations, color="grey", ax=axes[ii, 2])
        color = "red" if comp_significance < 0.05 else "black"
        axes[ii, 2].axvline(x=comp_correlation, color=color, linestyle="--", linewidth=2)
        axes[ii, 2].set_ylabel("")
        axes[ii, 2].set_yticks([])
        axes[ii, 2].tick_params(axis="x", labelsize=12)
        axes[ii, 2].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))

        if ii == 0:
            axes[ii, 0].set_title("Pattern CC", fontsize=15)
            axes[ii, 1].set_title("SW CC", fontsize=15)
            axes[ii, 2].set_title("Empirical Distribution", fontsize=15)
        if ii == cluster - 1:
            axes[ii, 2].set_xlabel(r"Corr(CC$_{\text{SW}}$, CC$_{\text{Distance}}$)", fontsize=15)

# %%

plt.rcParams["pdf.fonttype"] = 42   # embed editable TrueType fonts
plt.rcParams["svg.fonttype"] = "none"  # keep text as text in SVG

gs = True
fit = True
metric = "manhattan"
cluster = 5
lag = 0
x = 25

n = len(sw_metrics)
f = plt.figure(figsize=(6 * n, 10))
subfigs = f.subfigures(1, n, wspace=0.005)

info = mne.create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
info.set_montage(montage)

for sf, sw_metric in zip(np.atleast_1d(subfigs), sw_metrics):
    cca_fname = (
        cca_dir / "results"
        / f"results-rcc_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_10s.RData"
    )
    cca_dict = pyreadr.read_r(cca_fname)
    ch_names = [x.split("_")[1] for x in cca_dict["rcc.X.loadings"].index]
    ch_names = ["Fp1" if n_ == "FP1" else "Fpz" if n_ == "FPz" else n_ for n_ in ch_names]
    info = mne.create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
    info.set_montage(montage)

    axes = sf.subplots(cluster, 3)
    plot_cca(cca_dict, axes, cluster, ch_names, info, sw_metric)
    sf.suptitle(f"SW:{sw_metric.capitalize()}, Metric:{metric.capitalize()}, Fit:{fit}, GS:{gs}", fontsize=15, y=0.94)

f.savefig(figure_dir / f"sfigure_{x}.pdf")            # vector, use this for the paper
f.savefig(figure_dir / f"sfigure_{x}.svg")            # vector, editable
f.savefig(figure_dir / f"sfigure_{x}.png", dpi=600)   # high-res raster backup
# %%
