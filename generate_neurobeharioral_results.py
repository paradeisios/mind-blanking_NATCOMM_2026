# %%
import sys

sys.path.append("../")

from pathlib import Path
import itertools

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from utils.lists.list_fit import *
from utils.lists.list_gs import *
from utils.lists.list_lags import *
from utils.lists.list_parcel import *
from utils.lists.list_metrics import *
from utils.lists.list_clusters import *


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
distances_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "with_subcortical"
    / "distances"
    / "dataframes"
)

res_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "with_subcortical"
    / "distances"
    / "results"
)
distances_fig_dir = bids_dir / "derivatives" / "archive" / "figures" / "distances"
distances_fig_dir.mkdir(parents=True, exist_ok=True)

# %%
pal = sns.color_palette("dark")

palette_dict = {
    "ON": pal[0],  # Blue
    "MW": pal[1],  # Orange
    "MB": pal[2],  # Green
    "ExAlert": pal[3],
    "Alert": pal[4],  # Red
    "Sleepy": pal[5],  # Purple
    "ExSleepy": pal[6],  # Purple
}

# %%
metric = "manhattan"
cluster = 5
parcel = 100
gs = False
fit = False
lag = 0

# %%
distance_df_fname = list(
    distances_dir.rglob(
        f"distances2_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
    )
)[0]

distance_df = pd.read_csv(distance_df_fname)
distance_df.replace(
    {"MINDWANDER": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

res_fname = list(
    res_dir.rglob(
        f"results_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
    )
)[0]
res_df = pd.read_csv(res_fname)
res_df["contrast"] = (
    res_df["contrast"]
    .str.replace("ONTASK", "ON", regex=False)
    .str.replace("MINDWANDER", "MW", regex=False)
    .str.replace("MINDBLANK", "MB", regex=False)
)

# %%
f, a = plt.subplots(cluster, figsize=(4, 13))
for ii in range(cluster):
    t_res_df = res_df.query(f"pattern == 'P{ii+1}'").iloc[:10]
    t_res_df["color"] = t_res_df["p.value"].apply(
        lambda p: "red" if p < 0.05 else "grey"
    )
    t_res_df["y"] = range(t_res_df.shape[0], 0, -1)

    # Define shaded regions with colors
    a[ii].axvline(x=0, linestyle="--", color="black")
    a[ii].axhspan(ymin=0.5, ymax=3.5, color="lightblue", alpha=0.4)  # first group
    a[ii].axhspan(ymin=3.5, ymax=6.5, color="lightsteelblue", alpha=0.4)  # first group
    a[ii].axhspan(ymin=6.5, ymax=7.5, color="lightpink", alpha=0.4)
    a[ii].axhspan(
        ymin=7.5, ymax=t_res_df["y"].max() + 0.5, color="mistyrose", alpha=0.4
    )

    sns.scatterplot(
        data=t_res_df,
        x="estimate",
        y="y",
        ax=a[ii],
        hue="color",
        s=70,
        zorder=3,
        palette={"red": "red", "grey": "grey"},
        legend=False,
    )

    a[ii].hlines(
        y=t_res_df["y"].values,
        xmin=t_res_df["lower.CL"].values,
        xmax=t_res_df["upper.CL"].values,
        colors=t_res_df["color"],
    )

    a[ii].tick_params(axis="both", which="major", labelsize=12)
    a[ii].set_yticks(range(t_res_df.shape[0], 0, -1))
    a[ii].set_yticklabels([x.replace(" ", "") for x in t_res_df["contrast"].values])
    a[ii].set_ylabel(f"Manhattan distance from P{ii+1}", fontsize=12)
    a[ii].set_xlabel("")
    a[ii].spines["top"].set_visible(False)
    a[ii].spines["right"].set_visible(False)

f.tight_layout()
fig_out_name = distances_fig_dir / "figure_distances.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%


# # %%
#     t_res_df = res_df.query(f"pattern == 'P{ii+1}'").iloc[:10]
#     t_res_df["color"] = t_res_df["p.value"].apply(
#         lambda p: "red" if p < 0.05 else "grey"
#     )
#     t_res_df["y"] = range(t_res_df.shape[0], 0, -1)
#     t_res_df["y_flipped"] = t_res_df.shape[0] - t_res_df["y"]

#     a[ii].axhline(y=0, linestyle="--", color="black", lw=1.7)

#     sns.scatterplot(
#         data=t_res_df,
#         x="y_flipped",
#         y="estimate",
#         ax=a[ii],
#         hue="color",
#         s=70,
#         zorder=3,
#         palette={"red": "red", "grey": "grey"},
#         legend=False,
#     )

#     # Vertical lines (CI)
#     a[ii].vlines(
#         x=t_res_df["y_flipped"].values,
#         ymin=t_res_df["lower.CL"].values,
#         ymax=t_res_df["upper.CL"].values,
#         colors=t_res_df["color"],
#         lw=2,
#     )

#     a[ii].spines["top"].set_visible(False)
#     a[ii].spines["right"].set_visible(False)

#     a[ii].set_ylabel["right"].set_visible(False)
#     # %%

#     a[ii, 2].hlines(
#         y=patt_df["y"].values,
#         xmin=patt_df["lower.CL"].values,
#         xmax=patt_df["upper.CL"].values,
#         colors=patt_df["color"],
#     )

#     a[ii, 2].spines["top"].set_visible(False)
#     a[ii, 2].spines["right"].set_visible(False)
#     a[ii, 2].set_yticks(range(patt_df.shape[0], 0, -1))
#     a[ii, 2].set_yticklabels([x.replace(" ", "") for x in patt_df["contrast"].values])

#     a[ii, 2].set_ylabel("")
#     a[ii, 2].set_xlabel("", fontsize=14)

#     a[ii, 2].set_xlim(-115, 30)

#     a[0, 0].set_title("Main Effects: Mental States", fontsize=14)
#     a[0, 1].set_title("Main Effects: Vigilance", fontsize=14)
#     a[0, 2].set_title("Main and Simple Contrasts", fontsize=14)


# %%
f, a = plt.subplots(cluster, 3, figsize=(10, 13))

for ii in range(cluster):

    alert_dict = {
        "data": distance_df.groupby(["subj_ID", "alert_state"])[f"P{ii+1}"]
        .mean()
        .reset_index(),
        "x": "alert_state",
        "y": f"P{ii+1}",
        "order": ["Alert", "Sleepy"],
    }
    mental_dict = {
        "data": distance_df.groupby(["subj_ID", "mental_state"])[f"P{ii+1}"]
        .mean()
        .reset_index(),
        "x": "mental_state",
        "y": f"P{ii+1}",
        "order": ["ON", "MW", "MB"],
    }

    sns.violinplot(
        **mental_dict,
        fill=None,
        inner=None,
        linewidth=2,
        cut=0,
        legend=False,
        ax=a[ii, 0],
        palette=palette_dict,
    )

    sns.stripplot(
        **mental_dict,
        jitter=0.3,
        size=5,
        alpha=0.3,
        ax=a[ii, 0],
        palette=palette_dict,
    )

    emmeans_mental_df = pd.read_csv(res_dir / f"emmeans_mental_P{ii+1}.csv")
    emmeans_mental_df = emmeans_mental_df.replace(
        {"ONTASK": "ON", "MINDWANDER": "MW", "MINDBLANK": "MB"}
    )

    sns.scatterplot(
        data=emmeans_mental_df,
        x="mental_state",
        y="emmean",
        hue="mental_state",
        s=70,
        zorder=3,
        ax=a[ii, 0],
        palette=palette_dict,
        legend=False,
    )

    for idx, row in emmeans_mental_df.iterrows():
        a[ii, 0].vlines(
            x=row["mental_state"],
            ymin=row["lower.CL"],
            ymax=row["upper.CL"],
            colors=palette_dict.get(row["mental_state"], "gray"),
            linestyle="-",
            lw=4,
        )

    # sns.pointplot(
    #     **mental_dict,
    #     errorbar=("ci", 95),
    #     estimator="median",
    #     linestyle="none",
    #     capsize=0.3,
    #     marker=None,
    #     legend=False,
    #     ax=a[ii, 0],
    #     palette=palette_dict,
    # )

    sns.violinplot(
        **alert_dict,
        fill=None,
        inner=None,
        linewidth=2,
        cut=0,
        legend=False,
        ax=a[ii, 1],
        palette=palette_dict,
    )

    sns.stripplot(
        **alert_dict,
        jitter=0.3,
        size=5,
        alpha=0.3,
        ax=a[ii, 1],
        palette=palette_dict,
    )

    # sns.pointplot(
    #     **alert_dict,
    #     errorbar=("ci", 95),
    #     estimator="median",
    #     linestyle="none",
    #     capsize=0.3,
    #     marker=None,
    #     legend=False,
    #     ax=a[ii, 1],
    #     palette=palette_dict,
    # )

    emmeans_alert_df = pd.read_csv(res_dir / f"emmeans_alert_P{ii+1}.csv")

    sns.scatterplot(
        data=emmeans_alert_df,
        x="alert_state",
        y="emmean",
        hue="alert_state",
        s=70,
        zorder=3,
        ax=a[ii, 1],
        palette=palette_dict,
        legend=False,
    )

    for idx, row in emmeans_alert_df.iterrows():
        a[ii, 1].vlines(
            x=row["alert_state"],
            ymin=row["lower.CL"],
            ymax=row["upper.CL"],
            colors=palette_dict.get(row["alert_state"], "gray"),
            linestyle="-",
            lw=4,
        )

    a[ii, 0].spines["top"].set_visible(False)
    a[ii, 1].spines["top"].set_visible(False)
    a[ii, 0].spines["right"].set_visible(False)
    a[ii, 1].spines["right"].set_visible(False)

    a[ii, 0].set_ylabel("")
    a[ii, 1].set_ylabel("")
    a[ii, 0].set_xlabel("")
    a[ii, 1].set_xlabel("")

    a[ii, 0].tick_params(axis="both", which="major", labelsize=12)
    a[ii, 1].tick_params(axis="both", which="major", labelsize=12)

    ymin = (
        min(alert_dict["data"][f"P{ii+1}"].min(), mental_dict["data"][f"P{ii+1}"].min())
        - 50
    )
    ymax = (
        min(alert_dict["data"][f"P{ii+1}"].max(), mental_dict["data"][f"P{ii+1}"].max())
        + 100
    )
    a[ii, 0].set_ylim(ymin, ymax)
    a[ii, 1].set_ylim(ymin, ymax)

    a[ii, 0].set_yticks(
        np.linspace(
            np.round(ymin / 100) * 100, np.round(ymax / 100) * 100, 5, dtype=int
        )
    )
    a[ii, 1].set_yticks([])
    a[ii, 2].axvline(x=0, linestyle="--")
    patt_df = res_df.query(f"pattern == 'P{ii+1}'").iloc[:10]
    patt_df["color"] = patt_df["p.value"].apply(lambda p: "red" if p < 0.05 else "grey")
    patt_df["y"] = range(patt_df.shape[0], 0, -1)

    sns.scatterplot(
        data=patt_df,
        x="estimate",
        y="y",
        ax=a[ii, 2],
        hue="color",
        palette={"red": "red", "grey": "grey"},
        legend=False,  # Optional: hides the legend if you don't need it
    )

    a[ii, 2].hlines(
        y=patt_df["y"].values,
        xmin=patt_df["lower.CL"].values,
        xmax=patt_df["upper.CL"].values,
        colors=patt_df["color"],
    )

    a[ii, 2].spines["top"].set_visible(False)
    a[ii, 2].spines["right"].set_visible(False)
    a[ii, 2].set_yticks(range(patt_df.shape[0], 0, -1))
    a[ii, 2].set_yticklabels([x.replace(" ", "") for x in patt_df["contrast"].values])

    a[ii, 2].set_ylabel("")
    a[ii, 2].set_xlabel("", fontsize=14)

    a[ii, 2].set_xlim(-115, 30)

    a[0, 0].set_title("Main Effects: Mental States", fontsize=14)
    a[0, 1].set_title("Main Effects: Vigilance", fontsize=14)
    a[0, 2].set_title("Main and Simple Contrasts", fontsize=14)

    for ii in range(cluster):
        a[ii, 0].set_ylabel(f"Manhattan Distance from P{ii+1}", fontsize=12)

    f.tight_layout()

    fig_out_name = distances_fig_dir / "figure_distances.svg"
    f.savefig(fig_out_name, format="svg", dpi=300)

# %%

# %%
combinations = list(itertools.product(metrics, clusters, parcels, gs_opt, fit_opt))

combinations = [
    ("manhattan", 5, 100, "no", "no"),
    ("manhattan", 5, 100, "no", "yes"),
    ("manhattan", 5, 100, "yes", "no"),
    ("manhattan", 5, 100, "yes", "yes"),
]

for iteration, (metric, cluster, parcel, gs, fit) in enumerate(combinations):

    fit = True if fit == "yes" else False
    gs = True if gs == "yes" else False

    print(iteration, metric, cluster, parcel, gs, fit)

    f, a = plt.subplots(cluster, len(lags), figsize=(9, 17), sharey=True)
    f.subplots_adjust(hspace=0.2, wspace=0.1)

    for lag in lags:

        res_fname = list(
            res_dir.rglob(
                f"results_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
            )
        )[0]
        res_df = pd.read_csv(res_fname)
        res_df["contrast"] = (
            res_df["contrast"]
            .str.replace("ONTASK", "ON", regex=False)
            .str.replace("MINDWANDER", "OFF", regex=False)
            .str.replace("MINDBLANK", "MB", regex=False)
        )
        for k in range(cluster):

            a[k, lag].axvline(x=0, linestyle="--")
            patt_df = res_df.query(f"pattern == 'P{k+1}'").iloc[:10]
            patt_df = patt_df.assign(
                color=patt_df["p.value"].apply(
                    lambda p: "red" if p < 0.05 else "black"
                ),
                y=range(10, 0, -1),
            )
            sns.scatterplot(
                data=patt_df,
                x="estimate",
                y="y",
                ax=a[k, lag],
                hue="color",
                palette={"red": "red", "black": "black"},
                legend=False,  # Optional: hides the legend if you don't need it
            )

            a[k, lag].hlines(
                y=patt_df["y"].values,
                xmin=patt_df["lower.CL"].values,
                xmax=patt_df["upper.CL"].values,
                colors=patt_df["color"],
            )

            a[k, lag].spines["top"].set_visible(False)
            a[k, lag].spines["right"].set_visible(False)
            a[k, lag].set_yticks(range(10, 0, -1))
            a[k, lag].set_yticklabels(
                [x.replace(" ", "") for x in patt_df["contrast"].values]
            )

            if k + 1 == cluster:
                a[k, lag].set_xlabel(f"Lag {lag}")
            else:
                a[k, lag].set_xlabel(f"")

            a[k, lag].set_ylabel(f"Pattern {k+1}")

    f.suptitle(
        f"Brain-behavioral coupling: Metric {metric}, k {cluster}, Parcel {parcel}, Regress GS {gs}, Regress Events {fit}"
    )
    f.tight_layout()

    # fig_out_name = (
    #     distances_fig_dir
    #     / f"figure_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.png"
    # )

    fig_out_name = distances_fig_dir / f"sfigure_{18+iteration}.png"
    f.savefig(fig_out_name, dpi=300)

    fig_out_name = distances_fig_dir / f"sfigure_{18+iteration}.svg"
    f.savefig(fig_out_name, dpi=300, format="svg")

    fig_out_name = distances_fig_dir / f"sfigure_{18+iteration}.pdf"
    f.savefig(fig_out_name, dpi=300, format="pdf")

    plt.close(f)


# %%
