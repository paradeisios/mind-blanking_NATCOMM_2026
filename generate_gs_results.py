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


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
gs_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "with_subcortical"
    / "global_signal"
)
gs_fig_dir = bids_dir / "derivatives" / "archive" / "figures" / "global_signal"
gs_fig_dir.mkdir(parents=True, exist_ok=True)
# %%
pal = sns.color_palette("dark")

palette_dict = {
    "ON": pal[0],  # Blue
    "OFF": pal[1],  # Orange
    "MB": pal[2],  # Green
    "ExAlert": pal[3],
    "Alert": pal[4],  # Red
    "Sleepy": pal[5],  # Purple
    "ExSleepy": pal[6],  # Purple
}

# %%
parcel = 100
lag = 0
gs = False
fit = False


# %%
data_fname = (
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"dataframe_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)


gs_df = pd.read_csv(data_fname)
gs_df.replace({"MINDWANDER": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True)


mental_estimate_df = pd.DataFrame(
    {
        "mental_state": ["ON", "OFF", "MB"],
        "response": [0.5182092, 0.5197029, 0.5644388],
        "asymp.LCL": [0.4725323, 0.4740880, 0.5098058],
        "asymp.UCL": [0.5683015, 0.5697066, 0.6249266],
    }
).round(3)

alert_estimate_df = pd.DataFrame(
    {
        "alert_state": ["Sleepy", "Alert"],
        "response": [0.5679402, 0.5015129],
        "asymp.LCL": [0.5179069, 0.4560817],
        "asymp.UCL": [0.6228072, 0.5514696],
    }
).round(3)


interaction_df = pd.DataFrame(
    {
        "contrast": [
            "Sleepy:ON-MW",
            "Sleepy:ON-MB",
            "Sleepy:MW-MB",
            "Alert:ON-MW",
            "Alert:ON-MB",
            "Alert:MW-MB",
        ],
        "estimate": [
            0.044142377,
            -0.041953838,
            -0.086096215,
            -0.049898711,
            -0.128951993,
            -0.079053282,
        ],
        "asymp.LCL": [
            -0.019561518,
            -0.118819428,
            -0.152001857,
            -0.099774580,
            -0.239858004,
            -0.194319799,
        ],
        "asymp.UCL": [
            0.1078463,
            0.03491175,
            -0.02019057,
            -0.000022843,
            -0.01804598,
            0.03621324,
        ],
        "p.value": [
            0.1457155,
            0.1913306,
            0.005290987,
            0.02492536,
            0.01613205,
            0.1006182,
        ],
    }
).round(3)

# %%
f = plt.figure(figsize=(12, 5))

a0 = f.add_subplot(1, 3, 1)
a1 = f.add_subplot(1, 3, 2, sharey=a0)
a2 = f.add_subplot(1, 3, 3)

a = [a0, a1, a2]

plt.setp(a1.get_yticklabels(), visible=False)

mental_plot_dict = {
    "data": gs_df.groupby(["subj_ID", "mental_state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "mental_state",
    "y": "global_signal_amplitude",
    "order": ["ON", "OFF", "MB"],
}


sns.violinplot(
    **mental_plot_dict,
    fill=None,
    inner=None,
    linewidth=2,
    cut=0,
    legend=False,
    ax=a[0],
    palette=palette_dict,
)


sns.stripplot(
    **mental_plot_dict,
    jitter=0.3,
    size=8,
    alpha=0.3,
    ax=a[0],
    palette=palette_dict,
)

sns.scatterplot(
    data=mental_estimate_df,
    x="mental_state",
    y="response",
    hue="mental_state",
    s=50,
    zorder=3,
    ax=a[0],
    palette=palette_dict,
    legend=False,
)

for idx, row in mental_estimate_df.iterrows():
    a[0].vlines(
        x=row["mental_state"],
        ymin=row["asymp.LCL"],
        ymax=row["asymp.UCL"],
        colors=palette_dict.get(row["mental_state"], "gray"),
        linestyle="-",
        lw=4,
    )


# sns.pointplot(
#     **mental_plot_dict,
#     errorbar=("ci", 95),
#     estimator="median",
#     linestyle="none",
#     capsize=0.3,
#     marker=None,
#     legend=False,
#     ax=a[0],
#     palette=palette_dict,
# )

alert_plot_dict = {
    "data": gs_df.groupby(["subj_ID", "alert_state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "alert_state",
    "y": "global_signal_amplitude",
    "order": ["Alert", "Sleepy"],
}

sns.violinplot(
    **alert_plot_dict,
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    linewidth=2,
    ax=a[1],
    palette=palette_dict,
)

sns.stripplot(
    **alert_plot_dict,
    jitter=0.3,
    size=8,
    alpha=0.3,
    ax=a[1],
    palette=palette_dict,
)

sns.scatterplot(
    data=alert_estimate_df,
    x="alert_state",
    y="response",
    hue="alert_state",
    s=50,
    zorder=3,
    ax=a[1],
    palette=palette_dict,
    legend=False,
)

for idx, row in alert_estimate_df.iterrows():
    a[1].vlines(
        x=row["alert_state"],
        ymin=row["asymp.LCL"],
        ymax=row["asymp.UCL"],
        colors=palette_dict.get(row["alert_state"], "gray"),
        linestyle="-",
        lw=4,
    )

a[2].axvline(x=0, linestyle="--")
interaction_df["color"] = interaction_df["p.value"].apply(
    lambda p: "red" if p < 0.05 else "grey"
)
interaction_df["y"] = range(interaction_df.shape[0], 0, -1)

sns.scatterplot(
    data=interaction_df,
    x="estimate",
    y="y",
    ax=a[2],
    hue="color",
    s=70,
    zorder=3,
    palette={"red": "red", "grey": "grey"},
    legend=False,
)

a[2].hlines(
    y=interaction_df["y"].values,
    xmin=interaction_df["asymp.LCL"].values,
    xmax=interaction_df["asymp.UCL"].values,
    colors=interaction_df["color"],
)


# sns.pointplot(
#     **alert_plot_dict,
#     errorbar=("ci", 95),
#     estimator="median",
#     linestyle="none",
#     capsize=0.3,
#     marker=None,
#     legend=False,
#     ax=a[1],
#     palette=palette_dict,
# )

a[0].tick_params(axis="y", which="major", labelsize=16)
a[0].tick_params(axis="x", which="major", labelsize=16)
a[1].tick_params(axis="x", which="major", labelsize=16)
a[2].tick_params(axis="x", which="major", labelsize=16)


a[0].set_ylabel("Global Signal Amplitude (a.u.)", size=18)

a[0].spines["top"].set_visible(False)
a[0].spines["right"].set_visible(False)
a[1].spines["top"].set_visible(False)
a[1].spines["right"].set_visible(False)
a[0].set_xlabel("")
a[1].set_xlabel("")
a[0].set_ylim(0.1, 1.7)

a[2].set_yticks(range(interaction_df.shape[0], 0, -1))
a[2].set_yticklabels([x.replace(" ", "") for x in interaction_df["contrast"].values])
a[2].set_ylabel("")
a[2].set_xlabel("", fontsize=14)

f.tight_layout()
fig_out_name = gs_fig_dir / "figure_gs.svg"
f.savefig(fig_out_name, format="svg", dpi=300)
# %%
####################################################################################################
combinations = list(itertools.product(parcels, gs_opt, fit_opt))

for parcel, gs, fit in combinations:

    gs = True if gs == "yes" else False
    fit = True if fit == "yes" else False

    f, a = plt.subplots(3, 2, figsize=(12, 15))
    plt.subplots_adjust(left=0.1, right=0.95, wspace=0.1)

    for lag in lags:

        data_fname = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / "results"
            / f"dataframe_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
        )

        data_df = pd.read_csv(data_fname)

        data_df.replace(
            {"MINDWANDER": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
        )

        mental_plot_dict = {
            "data": data_df.groupby(["subj_ID", "mental_state"])[
                "global_signal_amplitude"
            ]
            .mean()
            .reset_index(),
            "x": "mental_state",
            "y": "global_signal_amplitude",
            "order": ["ON", "OFF", "MB"],
        }

        alert_plot_dict = {
            "data": data_df.groupby(["subj_ID", "alert_state"])[
                "global_signal_amplitude"
            ]
            .mean()
            .reset_index(),
            "x": "alert_state",
            "y": "global_signal_amplitude",
            "order": ["Alert", "Sleepy"],
        }

        sns.violinplot(
            **mental_plot_dict,
            fill=None,
            inner=None,
            linewidth=2,
            cut=0,
            legend=False,
            ax=a[lag, 0],
            palette=palette_dict,
        )

        sns.violinplot(
            **alert_plot_dict,
            fill=None,
            inner=None,
            linewidth=2,
            cut=0,
            legend=False,
            ax=a[lag, 1],
            palette=palette_dict,
        )

        sns.pointplot(
            **mental_plot_dict,
            errorbar=("ci", 95),
            estimator="median",
            linestyle="none",
            capsize=0.3,
            marker=None,
            legend=False,
            ax=a[lag, 0],
            palette=palette_dict,
        )

        sns.pointplot(
            **alert_plot_dict,
            errorbar=("ci", 95),
            estimator="median",
            linestyle="none",
            capsize=0.3,
            marker=None,
            legend=False,
            ax=a[lag, 1],
            palette=palette_dict,
        )

        sns.stripplot(
            **mental_plot_dict,
            jitter=0.3,
            size=10,
            alpha=0.5,
            ax=a[lag, 0],
            palette=palette_dict,
        )

        sns.stripplot(
            **alert_plot_dict,
            jitter=0.3,
            size=10,
            alpha=0.5,
            ax=a[lag, 1],
            palette=palette_dict,
        )

        a[lag, 0].set_xlabel("")
        a[lag, 0].set_ylabel(f"Global Signal Amplitude: Lag {lag}", fontsize=20)
        a[lag, 0].tick_params(axis="both", labelsize=20)

        a[lag, 1].set_xlabel("")
        a[lag, 1].set_ylabel("")
        a[lag, 1].tick_params(axis="both", labelsize=20)

    f.suptitle(f"Parcel: {parcel}, Regress GS: {gs}, Fit Events: {fit}", fontsize=20)
    f.tight_layout()

    fig_out_name = (
        gs_fig_dir
        / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.svg"
    )
    f.savefig(fig_out_name, format="svg", dpi=300)

    fig_out_name = (
        gs_fig_dir
        / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.png"
    )
    f.savefig(fig_out_name, format="png", dpi=300)

    fig_out_name = (
        gs_fig_dir
        / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.pdf"
    )
    f.savefig(fig_out_name, format="pdf", dpi=300)

# %%
