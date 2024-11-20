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
cca_fname = (
    cca_dir
    / "results"
    / f"results-rcc_sw_metric_{sw_metric}_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.RData"
)

result = pyreadr.read_r(cca_fname)

# %%

f, a = plt.subplots(cluster, 2, squeeze=False, figsize=(4, 9))  # Ensures 'a' is 2D

for ii in range(cluster):
    channel_names = [x.split("_")[1] for x in result["rcc.X.loadings"].index]
    amplitude_values = result["rcc.X.loadings"][ii].values

    sns.heatmap(
        result["rcc.Y.loadings"][ii].values.reshape(-1, 1), cmap="jet", ax=a[ii, 0]
    )
    a[ii, 0].set_xlabel("")
    a[ii, 0].set_xticks([])
    a[ii, 0].set_title("Pattern Distances")
    info = mne.create_info(ch_names=channel_names, sfreq=1000, ch_types="eeg")
    info.set_montage("standard_1020")

    plot_topomap(amplitude_values, info, axes=a[ii, 1], show=False)
    a[ii, 1].set_title("SW amplitude")


# %%
