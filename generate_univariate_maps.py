# %%
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import mne
import pyreadr

from utils.cca_helper import *

# %%
montage = get_montage()

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
cca_dir = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "cca"
figure_dir = bids_dir / "derivatives" / "archive" / "figures" / "cca"

# %%
res_fname = cca_dir / "results" / f"results-univariate_10s.RData"
res_dict = pyreadr.read_r(res_fname)

# %%
metrics = ["amplitude", "upslope", "downslope", "density"]
patterns = ["1", "2", "3", "4", "5"]

# %%
f, a = plt.subplots(len(metrics), len(patterns), figsize=(14, 10))

# Define vmin/vmax for consistent color scaling
vmin, vmax = -3.5, 3

for ii, metric in enumerate(metrics):
    for jj, pattern in enumerate(patterns):
        t_df = res_dict["df"].query(f"metric == '{metric}' and pattern == '{pattern}'")
        ch_names = [
            "Fp1" if n == "FP1" else "Fpz" if n == "FPz" else n
            for n in t_df["channel"].unique()
        ]
        info = mne.create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
        info.set_montage(montage)

        mne.viz.plot_topomap(
            t_df["t_vals"].values,
            info,
            show=False,
            cmap="jet",
            axes=a[ii, jj],
            vlim=(vmin, vmax),
            mask=t_df["p_val"] < 0.05,
            mask_params=dict(markersize=10, markerfacecolor="black"),
        )

    # Add metric label to the first column
    a[ii, 0].set_ylabel(metric, rotation=0, labelpad=50, fontsize=16, va="center")

# Add a single colorbar on the right
cbar_ax = f.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
f.colorbar(sm, cax=cbar_ax, label="t-values")

plt.tight_layout(rect=[0, 0, 0.9, 1])  # leave space for colorbar

# %%
