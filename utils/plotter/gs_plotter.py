# %%
import itertools
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

from statannotations.Annotator import Annotator

sns.set_context("talk")
sns.set_palette("colorblind")
state = 2024

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
gs_dir = bids_dir / "derivatives" / "analysis" / "global_signal"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
# %%
parcels = [100, 300, 600, 1000]
lags = [0, 1, 2]

pvals_mental = gs_dir / "mental_x_gs_results.csv"
pvals_mental = pd.read_csv(pvals_mental)
pvals_alert = gs_dir / "alert_x_gs_results.csv"
pvals_alert = pd.read_csv(pvals_alert)

mental_order = ["MINDBLANK", "MINDWANDER", "ONTASK"]
alert_order = ["ExSleepy", "Sleepy", "Alert", "ExAlert"]


# %%
pairs = list(itertools.combinations(mental_order, 2))

f, a = plt.subplots(len(parcels), len(lags), figsize=(24, 20))

for ii, parcel in enumerate(parcels):

    for jj, lag in enumerate(lags):
        # data io
        file = gs_dir / f"all_global_per_mental_lag_{lag}_parcel_{parcel}.csv"
        df = pd.read_csv(file)

        # create the pvals
        annot_df = pvals_mental.loc[
            (pvals_mental["parcel"] == parcel) & (pvals_mental["lag"] == lag)
        ]

        pvals = [
            annot_df.query(
                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
            )["pvalue"].values[0]
            for pair in pairs
        ]

        # setup plot
        plot_params = {"data": df, "x": "report", "y": "gs_std"}
        sns.barplot(**plot_params, ax=a[ii, jj], linewidth=2, capsize=0.1)

        # setup annotator
        annotator = Annotator(a[ii, jj], pairs, **plot_params)
        annotator.configure(
            test=None,
            loc="inside",
            text_format="simple",
            hide_non_significant=True,
        )
        annotator.set_pvalues(pvals)
        annotator.annotate()

        if jj == 0:
            a[ii, jj].set_ylabel("Global Signal SD")
        else:
            a[ii, jj].set_ylabel("")
        a[ii, jj].set_xlabel("")

        a[ii, jj].set_title(f"Parcel: {parcel}, Lag: {lag}")
f.tight_layout()
f.savefig(gs_dir / "gs_mental_total.png", dpi=300)
# %%
pairs = list(itertools.combinations(alert_order, 2))

f, a = plt.subplots(len(parcels), len(lags), figsize=(24, 20))

for ii, parcel in enumerate(parcels):

    for jj, lag in enumerate(lags):
        # data io
        file = gs_dir / f"all_global_per_alert_lag_{lag}_parcel_{parcel}.csv"
        df = pd.read_csv(file)

        # create the pvals
        annot_df = pvals_alert.loc[
            (pvals_alert["parcel"] == parcel) & (pvals_alert["lag"] == lag)
        ]

        pvals = [
            annot_df.query(
                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
            )["pvalue"].values[0]
            for pair in pairs
        ]

        # setup plot
        plot_params = {"data": df, "x": "report", "y": "gs_std", "order": alert_order}
        sns.barplot(**plot_params, ax=a[ii, jj], linewidth=2, capsize=0.1)

        # setup annotator
        annotator = Annotator(a[ii, jj], pairs, **plot_params)
        annotator.configure(
            test=None,
            loc="inside",
            text_format="simple",
            hide_non_significant=True,
        )
        annotator.set_pvalues(pvals)
        annotator.annotate()

        if jj == 0:
            a[ii, jj].set_ylabel("Global Signal SD")
        else:
            a[ii, jj].set_ylabel("")
        a[ii, jj].set_xlabel("")

        a[ii, jj].set_title(f"Parcel: {parcel}, Lag: {lag}")
f.tight_layout()
f.savefig(gs_dir / "gs_alert_total.png", dpi=300)
# %%
for parcel in parcels:
    pairs = list(itertools.combinations(mental_order, 2))

    f, a = plt.subplots(len(lags), len(pairs), figsize=(15, 12))

    for ii, lag in enumerate(lags):
        for jj, pair in enumerate(pairs):
            img_file = (
                gs_dir
                / f"{pair[0]}-{pair[1]}_global_signal_t_parcel_{parcel}_lag_{lag}.png"
            )
            img = mpimg.imread(img_file)
            a[ii, jj].imshow(img)
            a[ii, jj].set_title(f"{pair[0]}-{pair[1]}: Lag = {lag}")
            a[ii, jj].axis("off")

    f.suptitle(f"Parcellation: {parcel}", fontsize=20)
    f.tight_layout()

    f.savefig(gs_dir / f"gs_mental_per_roi_parcel_{parcel}.png", dpi=300)
# %%
f, a = plt.subplots(len(parcels), len(lags), figsize=(14, 15))
for ii, parcel in enumerate(parcels):
    for jj, lag in enumerate(lags):
        img_file = (
            gs_dir / f"Sleepy-Alert_global_signal_t_parcel_{parcel}_lag_{lag}.png"
        )
        img = mpimg.imread(img_file)
        a[ii, jj].imshow(img)
        a[ii, jj].set_title(f"Lag = {lag}, Parcellation = {parcel}", fontsize=14)
        a[ii, jj].axis("off")
f.suptitle("Sleepy - Alert", fontsize=20)
f.tight_layout()
f.savefig(gs_dir / f"gs_alert_per_roi.png", dpi=300)
# %%
