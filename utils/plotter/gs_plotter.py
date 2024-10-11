# %%
import itertools
from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

import ptitprince as pt
from statannotations.Annotator import Annotator

sns.set_context("talk")
sns.set_palette("colorblind")
state = 2024

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi" / "without_subcortical" / "from_nilearn"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
gs_dir = bids_dir / "derivatives" / "analysis" / "global_signal"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

# %%
parcels = [100]
lags = [0, 1, 2]

gs = False
fit_events = [True, False]

parcel = 100

# %%
mental_order = ["MINDBLANK", "MINDWANDER", "ONTASK"]
mental_pairs = list(itertools.combinations(mental_order, 2))

alert_order = ["ExSleepy", "Sleepy", "Alert", "ExAlert"]
alert_pairs = list(itertools.combinations(alert_order, 2))

# %%
for fit in fit_events:

    pvals_mental = (
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"results_global_mental_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
    )
    pvals_mental = pd.read_csv(pvals_mental)

    f, a = plt.subplots(1, len(lags), figsize=(20, 8))

    for ii, parcel in enumerate(parcels):

        for jj, lag in enumerate(lags):
            # data io
            file = (
                gs_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"lag_{lag}"
                / f"gs_global_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
            )
            df = pd.read_csv(file)

            # create the pvals
            annot_df = pvals_mental.loc[
                (pvals_mental["parcel"] == parcel) & (pvals_mental["lag"] == lag)
            ]

            pvals = [
                annot_df.query(
                    "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
                )["pvalue"].values[0]
                for pair in mental_pairs
            ]

            # setup plot
            plot_params = {
                "data": df,
                "x": "report",
                "y": "gs_norm",
                "order": mental_order,
            }
            pt.RainCloud(
                **plot_params,
                ax=a[jj],
                edgecolor="white",
                jitter=1,
                bw=0.5,
                width_viol=0.5,
            )

            # setup annotator
            annotator = Annotator(a[jj], mental_pairs, **plot_params)
            annotator.configure(
                test=None,
                loc="inside",
                text_format="simple",
                hide_non_significant=True,
            )
            annotator.set_pvalues(pvals)
            annotator.annotate()

            if jj == 0:
                a[jj].set_ylabel("Global Signal Amplitude")
            else:
                a[jj].set_ylabel("")
            a[jj].set_xlabel("")

            model_p = np.round(annot_df["panov"].unique(), 3)
            a[jj].set_title(f"Parcel: {parcel}, Lag: {lag}, model p: {model_p[0]}")

    f.tight_layout()
    f.savefig(
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"gs_global_mental_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png",
        dpi=300,
    )

# %%
for fit in [True, False]:
    f, a = plt.subplots(1, len(lags), figsize=(20, 8))

    pvals_alert = (
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"results_global_alert_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
    )
    pvals_alert = pd.read_csv(pvals_alert)

    for ii, parcel in enumerate(parcels):

        for jj, lag in enumerate(lags):
            # data io
            file = (
                gs_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"lag_{lag}"
                / f"gs_global_per_alert_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
            )
            df = pd.read_csv(file)

            # create the pvals
            annot_df = pvals_alert.loc[
                (pvals_alert["parcel"] == parcel) & (pvals_alert["lag"] == lag)
            ]

            pvals = [
                annot_df.query(
                    "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
                )["pvalue"].values[0]
                for pair in alert_pairs
            ]

            # setup plot
            plot_params = {
                "data": df,
                "x": "report",
                "y": "gs_std",
                "order": alert_order,
            }
            pt.RainCloud(
                **plot_params,
                ax=a[jj],
                edgecolor="white",
                jitter=1,
                bw=0.5,
                width_viol=0.5,
            )

            # setup annotator
            annotator = Annotator(a[jj], alert_pairs, **plot_params)
            annotator.configure(
                test=None,
                loc="inside",
                text_format="simple",
                hide_non_significant=True,
            )
            annotator.set_pvalues(pvals)
            annotator.annotate()

            if jj == 0:
                a[jj].set_ylabel("Global Signal Amplitude")
            else:
                a[jj].set_ylabel("")
            a[jj].set_xlabel("")

            model_p = np.round(annot_df["panov"].unique(), 3)
            a[jj].set_title(f"Parcel: {parcel}, Lag: {lag}, model p: {model_p[0]}")

    f.tight_layout()
    f.savefig(
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"gs_global_alert_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png",
        dpi=300,
    )
# %%
for parcel in parcels:
    pairs = list(itertools.combinations(mental_order, 2))

    f, a = plt.subplots(len(lags), len(pairs), figsize=(15, 12))

    for ii, lag in enumerate(lags):
        for jj, pair in enumerate(pairs):
            img_file = (
                gs_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"lag_{lag}"
                / f"{pair[0]}-{pair[1]}_gs_per_roi_mental_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png"
            )
            img = mpimg.imread(img_file)
            a[ii, jj].imshow(img)
            a[ii, jj].set_title(f"{pair[0]}-{pair[1]}: Lag = {lag}")
            a[ii, jj].axis("off")

    f.suptitle(f"Parcellation: {parcel}", fontsize=20)
    f.tight_layout()

    f.savefig(
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"gs_roi_mental_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png",
        dpi=300,
    )

# %%
f, a = plt.subplots(1, len(lags), figsize=(14, 5))
for ii, parcel in enumerate(parcels):
    for jj, lag in enumerate(lags):
        img_file = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"lag_{lag}"
            / f"Alert-Sleepy_gs_per_roi_alert_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png"
        )
        img = mpimg.imread(img_file)
        a[jj].imshow(img)
        a[jj].set_title(f"Lag = {lag}, Parcellation = {parcel}", fontsize=14)
        a[jj].axis("off")
f.suptitle("Alert - Sleepy", fontsize=20)
f.tight_layout()
f.savefig(
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"gs_roi_alert_parcel_{parcel}.png",
    dpi=300,
)
# %%

pvals_mental = (
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_global_mental_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
)
pvals_mental = pd.read_csv(pvals_mental)

f, a = plt.subplots(1,2,figsize=(12, 6))

for ii, parcel in enumerate(parcels):

    for jj, lag in enumerate(lags):
        # data io
        file = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"lag_{lag}"
            / f"gs_global_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
        )
        df = pd.read_csv(file)

        # create the pvals
        annot_df = pvals_mental.loc[
            (pvals_mental["parcel"] == parcel) & (pvals_mental["lag"] == lag)
        ]

        pvals = [
            annot_df.query(
                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
            )["pvalue"].values[0]
            for pair in mental_pairs
        ]

        # setup plot
        plot_params = {
            "data": df.groupby(["subj_ID","report"])["gs_norm"].mean().reset_index(),
            "x": "report",
            "y": "gs_norm",
            "order": mental_order,
        }
        pt.RainCloud(
            **plot_params,
            ax=a[0],
            edgecolor="white",
            jitter=1,
            bw=0.5,
            width_viol=0.5,
            pointplot = True,
            point_size=7
        )


        # setup annotator
        annotator = Annotator(a[0], mental_pairs, **plot_params)
        annotator.configure(
            test=None,
            loc="inside",
            text_format="simple",
            hide_non_significant=True,
        )
        annotator.set_pvalues(pvals)
        annotator.annotate()

        if jj == 0:
            a[0].set_ylabel("Global Signal Amplitude")
        else:
            a[0].set_ylabel("")
        a[0].set_xlabel("")

        model_p = np.round(annot_df["panov"].unique(), 3)
        a[0].set_title(f"Parcel: {parcel}, Lag: {lag}, model p: {model_p[0]}")

        a[0].annotate( "a",
                    xy=(-0.1, 1.05),
                    xycoords="axes fraction",
                    annotation_clip=False,
                    size=30,
                    fontweight="bold",
                )


#####################################################################################



pvals_alert = (
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_global_alert_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
)
pvals_alert = pd.read_csv(pvals_alert)

for ii, parcel in enumerate(parcels):

    for jj, lag in enumerate(lags):
        # data io
        file = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"lag_{lag}"
            / f"gs_global_per_alert_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
        )
        df = pd.read_csv(file)

        # create the pvals
        annot_df = pvals_alert.loc[
            (pvals_alert["parcel"] == parcel) & (pvals_alert["lag"] == lag)
        ]

        pvals = [
            annot_df.query(
                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
            )["pvalue"].values[0]
            for pair in alert_pairs
        ]

        # setup plot
        plot_params = {
            "data": df.groupby(["subj_ID","report"])["gs_norm"].mean().reset_index(),
            "x": "report",
            "y": "gs_norm",
            "order": alert_order,
        }
        pt.RainCloud(
            **plot_params,
            ax=a[1],
            edgecolor="white",
            jitter=1,
            bw=0.5,
            width_viol=0.5,
            pointplot = True,
            point_size=7
        )


        # setup annotator
        annotator = Annotator(a[1], alert_pairs, **plot_params)
        annotator.configure(
            test=None,
            loc="inside",
            text_format="simple",
            hide_non_significant=True,
        )
        annotator.set_pvalues(pvals)
        annotator.annotate()

        a[1].set_ylabel("")
        a[1].set_xlabel("")

        model_p = np.round(annot_df["panov"].unique(), 3)
        a[1].set_title(f"Parcel: {parcel}, Lag: {lag}, model p: {model_p[0]}")

        a[1].annotate( "b",
                    xy=(-0.1, 1.045),
                    xycoords="axes fraction",
                    annotation_clip=False,
                    size=30,
                    fontweight="bold",
                )

f.tight_layout()

# %%
# %%
for parcel in parcels:
    pairs = list(itertools.combinations(mental_order, 2))

    f, a = plt.subplots(1, len(pairs), figsize=(15, 12))

    for ii, lag in enumerate(lags):
        for jj, pair in enumerate(pairs):
            img_file = (
                gs_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"lag_{lag}"
                / f"{pair[0]}-{pair[1]}_gs_per_roi_mental_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png"
            )
            img = mpimg.imread(img_file)
            a[jj].imshow(img)
            a[jj].set_title(f"{pair[0]}-{pair[1]}: Lag = {lag}")
            a[jj].axis("off")

    f.suptitle(f"Parcellation: {parcel}", fontsize=20)
    f.tight_layout()



f, a = plt.subplots(1, 1, figsize=(14, 5))
for ii, parcel in enumerate(parcels):
    for jj, lag in enumerate(lags):
        img_file = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"lag_{lag}"
            / f"Alert-Sleepy_gs_per_roi_alert_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.png"
        )
        img = mpimg.imread(img_file)
        a.imshow(img)
        a.set_title(f"Lag = {lag}, Parcellation = {parcel}", fontsize=14)
        a.axis("off")
f.suptitle("Alert - Sleepy", fontsize=20)
# f.tight_layout()
# f.savefig(
#     gs_dir
#     / f"parcel_{parcel}"
#     / f"gs_{gs}"
#     / f"fit_events_{fit}"
#     / f"gs_roi_alert_parcel_{parcel}.png",
#     dpi=300,
# )
# %%
