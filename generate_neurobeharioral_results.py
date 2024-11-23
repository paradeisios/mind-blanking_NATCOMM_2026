# %%
from pathlib import Path
import itertools

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ptitprince as pt
from statannotations.Annotator import Annotator

from utils.io import extend_events
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters
from utils.lists.list_lags import lags
from utils.lists.list_items import items

# %%
color_dict = {
    x: sns.color_palette("colorblind")[ii]
    for ii, x in enumerate(
        ["ONTASK", "MINDWANDER", "MINDBLANK", "ExAlert", "ExSleepy", "Alert", "Sleepy"]
    )
}
alert_order = ["ExAlert", "Alert", "Sleepy", "ExSleepy"]
mental_order = ["ONTASK", "MINDWANDER", "MINDBLANK"]

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
distances_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "distances"
figure_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "figures" / "distances"
)

# %%
metric = "manhattan"
cluster = 5
parcel = 100
gs = False
fit = False
lag = 0
# %%
distance_df_fname = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"dataframe_coupling_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)

distance_results_fname = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"results_coupling_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)

distance_df = pd.read_csv(distance_df_fname)
results_df = pd.read_csv(distance_results_fname)

f, a = plt.subplots(cluster, 2, figsize=(10, 12))

for ii in range(cluster):

    ################# ALERT PLOTS ###########################
    alert_dict = {
        "data": distance_df,
        "x": "alert.state",
        "y": f"P{ii+1}",
        "order": alert_order,
    }
    pt.RainCloud(
        **alert_dict,
        ax=a[ii, 0],
        edgecolor="white",
        jitter=1,
        bw=0.7,
        width_viol=0.5,
        palette=color_dict,
    )

    a[ii, 0].set_ylabel(f"Distance from P{ii+1}", fontsize=12)
    a[ii, 0].set_xlabel("")

    cluster_alert_pvals_df = results_df.loc[
        (~results_df["contrast"].str.contains(":"))
        & (results_df["pattern"] == ii + 1)
        & (results_df["contrast"].str.contains("|".join(alert_order)))
    ]
    pairs = [
        (x.split(" - ")[0], x.split(" - ")[1])
        for x in cluster_alert_pvals_df["contrast"].values
    ]
    annotator = Annotator(a[ii, 0], pairs, **alert_dict)
    annotator.configure(test=None, text_format="simple", hide_non_significant=True)
    pvals = [
        x["p.value"] if (x["p.value"] < 0.05) and (x["panov"] < 0.05) else 1
        for _, x in cluster_alert_pvals_df.iterrows()
    ]
    annotator.set_pvalues(pvals)
    annotator.annotate()
    ################# MENTAL PLOTS ###########################
    mental_dict = {
        "data": distance_df,
        "x": "mental.state",
        "y": f"P{ii+1}",
        "order": mental_order,
    }

    pt.RainCloud(
        **mental_dict,
        ax=a[ii, 1],
        edgecolor="white",
        jitter=1,
        bw=0.5,
        width_viol=0.5,
        palette=color_dict,
    )

    a[ii, 1].set_ylabel("")
    a[ii, 1].set_xlabel("")
    a[ii, 1].set_xticklabels(["ONTASK", "OFFTASK", "BLANK"])

    cluster_mental_pvals_df = results_df.loc[
        (~results_df["contrast"].str.contains(":"))
        & (results_df["pattern"] == ii + 1)
        & (results_df["contrast"].str.contains("|".join(mental_order)))
    ]

    pairs = [
        (x.split(" - ")[0], x.split(" - ")[1])
        for x in cluster_mental_pvals_df["contrast"].values
    ]
    annotator = Annotator(a[ii, 1], pairs, **mental_dict)
    annotator.configure(test=None, text_format="simple", hide_non_significant=True)
    pvals = [
        x["p.value"] if (x["p.value"] < 0.05) and (x["panov"] < 0.05) else 1
        for _, x in cluster_mental_pvals_df.iterrows()
    ]
    annotator.set_pvalues(pvals)
    annotator.annotate()
a[0, 0].annotate(
    "a",
    xy=(-0.1, 1.01),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)
a[0, 1].annotate(
    "b",
    xy=(-0.1, 1.01),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)
f.savefig(
    figure_dir
    / f"res_distances_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.png",
    dpi=300,
    bbox_inches="tight",
)
f.savefig(
    figure_dir
    / f"res_distances_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.pdf",
    dpi=300,
    format="pdf",
    bbox_inches="tight",
)

# %%
parcels = [100]
combinations = list(itertools.product(metrics, gs_opt, fit_opt))

# %%
total_plots = len(items) * len(lags) * len(parcels) * len(combinations)
curr_plot = 0
# %%
for item in items:

    order = (
        ["ONTASK", "MINDWANDER", "MINDBLANK"]
        if item == "mental"
        else ["ExAlert", "Alert", "Sleepy", "ExSleepy"]
    )
    xticks = (
        ["ONTASK", "OFFTASK", "BLANK"]
        if item == "mental"
        else ["EXALERT", "ALERT", "SLEEPY", "EXSLEEPY"]
    )

    for lag in lags:

        for parcel in parcels:

            for iter, (metric, gs, fit) in enumerate(combinations):

                curr_plot += 1
                print(
                    f"Working on plot {curr_plot}/{total_plots} --- State: {item}, Metric: {metric}, Lag: {lag}, Parcel: {parcel}, GS: {gs}, Fit: {fit}"
                )

                fit = True if fit == "yes" else False
                gs = True if gs == "yes" else False

                f, a = plt.subplots(len(clusters), max(clusters), figsize=(16, 10))

                used_indices = []

                for ii, cluster in enumerate(clusters):

                    distance_file = (
                        distances_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"distances_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.tsv.gz"
                    )

                    distance_df = pd.read_csv(distance_file, sep="\t")

                    for centroid in range(cluster):
                        centroid_df = distance_df.copy().query(
                            f"centroid == 'P{centroid+1}'"
                        )
                        centroid_df.loc[:, "report"] = centroid_df[f"{item}"].str.split(
                            "_", expand=True
                        )[0]
                        centroid_df = centroid_df.replace(
                            {"report": {"NORECALL": "MINDBLANK"}}
                        ).reset_index()
                        extended_array, time_array = extend_events(
                            df=centroid_df,
                            events_column="report",
                            how_many=6,
                            lag=lag,
                            extend=0,
                        )
                        centroid_df["state"] = extended_array
                        centroid_df = centroid_df.query('state != "-1"')

                        pvals_file = (
                            distances_dir
                            / f"parcel_{parcel}"
                            / f"gs_{gs}"
                            / f"fit_events_{fit}"
                            / "results"
                            / f"results_distances-item-{item}_metric-{metric}_cluster-{cluster}_centroid-{centroid+1}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
                        )
                        pvals_df = pd.read_csv(pvals_file)

                        plot_df = (
                            centroid_df.groupby(["subj_ID", "state"])[f"{metric}"]
                            .mean()
                            .reset_index()
                        )

                        plot_dict = {
                            "data": plot_df,
                            "x": "state",
                            "y": f"{metric}",
                            "order": order,
                        }

                        sns.stripplot(
                            **plot_dict, color="black", alpha=0.5, ax=a[ii, centroid]
                        )
                        sns.pointplot(**plot_dict, color="black", ax=a[ii, centroid])
                        sns.violinplot(
                            **plot_dict,
                            linecolor="black",
                            linewidth=2,
                            ax=a[ii, centroid],
                        )

                        pairs = [
                            (x.split(" - ")[0], x.split(" - ")[1])
                            for x in pvals_df["contrast"].values
                        ]
                        annotator = Annotator(
                            a[ii, centroid], pairs, verbose=0, **plot_dict
                        )
                        annotator.configure(
                            test=None,
                            text_format="simple",
                            hide_non_significant=True,
                            fontsize=8,
                        )
                        pvals = [
                            (
                                x["p.value"]
                                if (x["p.value"] < 0.05) and (x["panov"] < 0.05)
                                else 1
                            )
                            for _, x in pvals_df.iterrows()
                        ]
                        annotator.set_pvalues(pvals)
                        annotator.annotate()

                        if centroid == 0:
                            a[ii, centroid].set_ylabel(
                                f"{metric.capitalize()} Distance", size=10
                            )
                        else:
                            a[ii, centroid].set_ylabel("")

                        a[ii, centroid].set_yticks([])

                        a[ii, centroid].set_xlabel("")
                        a[ii, centroid].set_xticklabels(xticks)

                        labelsize = 9 if item == "mental" else 7
                        a[ii, centroid].tick_params(
                            axis="x", which="major", labelsize=labelsize
                        )

                        used_indices.append((ii, centroid))

                for i, row in enumerate(a):
                    for j, ax in enumerate(row):
                        if (i, j) not in used_indices:
                            ax.set_visible(False)

                f.suptitle(f"Lag:{lag}, Parcel : {parcel}, GS: {gs}, Fit: {fit}")
                f.tight_layout(pad=0.7)

                out_dir = figure_dir / f"parcel_{parcel}"
                out_dir.mkdir(exist_ok=True, parents=True)
                f.savefig(
                    out_dir
                    / f"item-{item}_metric-{metric}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_distance-figure.png",
                    dpi=300,
                )

                plt.close(f)
