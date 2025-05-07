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
gs_df.replace(
    {"MINDWANDER": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

# %%
f, a = plt.subplots(1, 2, figsize=(12, 6),sharey=True)

mental_plot_dict = {
    "data": gs_df.groupby(["subj_ID", "mental_state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "mental_state",
    "y": "global_signal_amplitude",
    "order": ["ON","OFF","MB"],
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
    size=10,
    alpha=0.5,
    ax=a[0],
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
    ax=a[0],
    palette=palette_dict,
)

alert_plot_dict = {
    "data": gs_df.groupby(["subj_ID", "alert_state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "alert_state",
    "y": "global_signal_amplitude",
    "order": ["Alert","Sleepy"],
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
    size=10,
    alpha=0.5,
    ax=a[1],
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
    ax=a[1],
    palette=palette_dict,
)

a[0].tick_params(axis="y", which="major", labelsize=18)
a[0].tick_params(axis="x", which="major", labelsize=22)
a[1].tick_params(axis="x", which="major", labelsize=22)
a[0].set_ylabel("Global Signal Amplitude (a.u.)", size=22)
a[0].spines["top"].set_visible(False)
a[0].spines["right"].set_visible(False)
a[1].spines["top"].set_visible(False)
a[1].spines["right"].set_visible(False)
a[0].set_xlabel("")
a[1].set_xlabel("")
a[0].set_ylim(0.1, 1.8)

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
            "data": data_df.groupby(["subj_ID", "mental_state"])["global_signal_amplitude"]
            .mean()
            .reset_index(),
            "x": "mental_state",
            "y": "global_signal_amplitude",
            "order": ["ON","OFF","MB"],
        }

        alert_plot_dict = {
            "data": data_df.groupby(["subj_ID", "alert_state"])["global_signal_amplitude"]
            .mean()
            .reset_index(),
            "x": "alert_state",
            "y": "global_signal_amplitude",
            "order": ["Alert","Sleepy"],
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

    fig_out_name = gs_fig_dir / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.svg"
    f.savefig(fig_out_name, format="svg", dpi=300)

    fig_out_name = gs_fig_dir / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.png"
    f.savefig(fig_out_name, format="png", dpi=300)

    fig_out_name = gs_fig_dir / f"sfigure_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.pdf"
    f.savefig(fig_out_name, format="pdf", dpi=300)

# %%
