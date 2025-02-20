# %%
from pathlib import Path
import itertools

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
import arviz as az
import pyreadr
import mne

from utils.lists.list_sw_metrics import sw_metrics
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
cca_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "cca"
figure_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "figures" / "cca"
)
figure_dir.mkdir(parents=True, exist_ok=True)
# %%
combinations = list(
    itertools.product(sw_metrics, metrics, clusters, parcels, gs_opt, fit_opt)
)

# %%
for sw_metric, metric, cluster, parcel, gs, fit in combinations:

    gs = True if gs == "yes" else False
    fit = True if fit == "yes" else False

    print(sw_metric, metric, cluster, parcel, gs, fit)

    cca_fname = (
        cca_dir
        / "results"
        / f"results-rcc_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.RData"
    )

    cca_dict = pyreadr.read_r(cca_fname)
    ch_names = [x.split("_")[1] for x in cca_dict["rcc.X.loadings"].index]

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
            cmap="jet",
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
        info.set_montage("standard_1020")
        mne.viz.plot_topomap(
            sw_metric_loadings,
            info,
            axes=a[ii, 1],
            show=False,
            vlim=(-1, 1),
            cmap="jet",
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

    f.savefig(
        figure_dir
        / f"cca_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.png",
        dpi=300,
        bbox_inches="tight",
    )
    f.savefig(
        figure_dir
        / f"cca_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.pdf",
        format="pdf",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(f)
# %%
