# %%
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyreadr
import mne
from mne.channels import make_standard_montage
from mne.viz import plot_topomap

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
cca_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "cca"

# %%
metric = "manhattan"
sw_metric = "amplitude"
cluster = 5
parcel = 100
gs = False
fit = False

# %%
for sw_metric in ["amplitude"]:

    cca_fname = (
        cca_dir
        / "results"
        / f"results-rcc_sw-metric-{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.RData"
    )

    result = pyreadr.read_r(cca_fname)

    f, a = plt.subplots(cluster, 3, figsize=(5, 9))

    for ii in range(cluster):
        channel_names = [x.split("_")[1] for x in result["rcc.X.loadings"].index]
        amplitude_values = result["rcc.X.loadings"][ii].values

        sns.heatmap(
            result["rcc.Y.loadings"][ii].values.reshape(-1, 1),
            cmap="jet",
            ax=a[ii, 0],
            vmax=1,
            vmin=-1,
            cbar_kws={"ticks": [-1, 0, 1]},
        )
        a[ii, 0].set_xlabel("")
        a[ii, 0].set_xticks([])
        a[ii, 0].set_yticklabels([f"P{x+1}" for x in range(cluster)], rotation=0)
        info = mne.create_info(ch_names=channel_names, sfreq=1000, ch_types="eeg")
        info.set_montage("standard_1020")

        plot_topomap(
            amplitude_values, info, axes=a[ii, 1], show=False, vlim=(-1, 1), cmap="jet"
        )

        sns.histplot(x=result["rcc.correlations.perms"][ii], ax=a[ii, 2])
        a[ii, 2].axvline(
            result["rcc.correlations"].iloc[ii].values[0],
            color="red",
            linestyle="--",
            linewidth=2,
        )
        a[ii, 2].set_ylabel("")
        a[ii, 2].set_xlabel("Pearson's r", fontsize=11)
        a[ii, 2].set_yticks([])
        a[ii, 2].tick_params(axis="x", labelsize=9)

        if ii == 0:
            a[ii, 0].set_title("Pattern Distances", fontsize=11)
            a[ii, 1].set_title(f"SW {sw_metric}", fontsize=11)
            a[ii, 2].set_title(f"Empirical Null Distribution", fontsize=11)
# %%
