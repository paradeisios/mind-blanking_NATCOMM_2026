# %%
import sys

sys.path.append("../")

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from lib.constants import GS_DIR, GS_FIG_DIR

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
GS_FIG_DIR.mkdir(exist_ok=True, parents=True)

# %% main plot params
parcel = 100
regress_gs = False
regress_task = False
lag = 0

n_roi = parcel + 32

gs_fname = (
    GS_DIR
    / "results"
    / f"dataframe_all-subjects_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}_lag-{lag}_gs.tsv"
)

gs_df = pd.read_csv(gs_fname, sep="\t")

gs_df.replace(
    {
        "NORECALL": "MB",
        "OFFTASK": "OFF",
        "ONTASK": "ON",
        "MINDBLANK": "MB",
        # "ExSleepy": "Sleepy",
        # "ExAlert": "Alert",
    },
    inplace=True,
)

gs_df_subject_level = (
    gs_df.groupby(["subj_id", "mental", "alert"])["global_signal_hilbert"]
    .median()
    .reset_index()
)


f = plt.figure(figsize=(7, 6))
gs = gridspec.GridSpec(2, 2, figure=f)

# Create subplots
a1 = f.add_subplot(gs[0, 0])  # Top-left
a2 = f.add_subplot(gs[0, 1])  # Top-right
a3 = f.add_subplot(gs[1, :])  # Bottom spanning entire row


sns.violinplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a1,
    palette=palette_dict,
)

sns.stripplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    size=6,
    alpha=0.2,
    ax=a1,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    ax=a1,
    marker=None,
    palette=palette_dict,
)

a1.set_ylim(0, 4.5)
a1.set_xlabel("")
a1.set_ylabel("Global Signal Amplitude (a.u.)", size=11)
a1.tick_params(axis="both", which="major", labelsize=12)
a1.spines["top"].set_visible(False)
a1.spines["right"].set_visible(False)

sns.violinplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a2,
    palette=palette_dict,
)


sns.stripplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    size=6,
    alpha=0.2,
    ax=a2,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    ax=a2,
    palette=palette_dict,
)

a2.set_ylim(0, 4.5)
a2.set_xlabel("")
a2.set_ylabel("")
a2.tick_params(axis="both", which="major", labelsize=12)
a2.spines["top"].set_visible(False)
a2.spines["right"].set_visible(False)


sns.violinplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    hue="mental",
    hue_order=["ON", "OFF", "MB"],
    fill=None,
    inner=None,
    cut=0,
    ax=a3,
    palette=palette_dict,
)

sns.stripplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    hue_order=["ON", "OFF", "MB"],
    hue="mental",
    dodge=True,
    size=6,
    alpha=0.2,
    ax=a3,
    legend=False,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    hue="mental",
    hue_order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    dodge=0.54,
    capsize=0.1,
    marker=None,
    legend=False,
    palette=palette_dict,
)

a3.set_ylim(0, 4.5)
a3.set_xlabel("")
a3.set_ylabel("Global Signal Amplitude (a.u.)", size=11)
a3.tick_params(axis="both", which="major", labelsize=12)
a3.spines["top"].set_visible(False)
a3.spines["right"].set_visible(False)
a3.legend(prop={"size": 12}, loc="upper left")

fig_out_name = (
    GS_FIG_DIR
    / f"figurer_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}_lag-{lag}_gs.svg"
)
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
n_roi = parcel + 32

gs_fname = (
    GS_DIR
    / "results"
    / f"dataframe_all-subjects_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}_lag-{lag}_gs.tsv"
)

gs_df = pd.read_csv(gs_fname, sep="\t")

gs_df.replace(
    {
        "NORECALL": "MB",
        "OFFTASK": "OFF",
        "ONTASK": "ON",
        "MINDBLANK": "MB",
        "ExSleepy": "Sleepy",
        "ExAlert": "Alert",
    },
    inplace=True,
)

gs_df_subject_level = (
    gs_df.groupby(["subj_id", "mental", "alert"])["global_signal_hilbert"]
    .median()
    .reset_index()
)


f = plt.figure(figsize=(7, 6))
gs = gridspec.GridSpec(2, 2, figure=f)

# Create subplots
a1 = f.add_subplot(gs[0, 0])  # Top-left
a2 = f.add_subplot(gs[0, 1])  # Top-right
a3 = f.add_subplot(gs[1, :])  # Bottom spanning entire row


sns.violinplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a1,
    palette=palette_dict,
)

sns.stripplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    size=6,
    alpha=0.2,
    ax=a1,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="mental",
    y="global_signal_hilbert",
    order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    ax=a1,
    marker=None,
    palette=palette_dict,
)

a1.set_xlabel("")
a1.set_ylabel("Global Signal Amplitude (a.u.)", size=11)
a1.tick_params(axis="both", which="major", labelsize=12)
a1.spines["top"].set_visible(False)
a1.spines["right"].set_visible(False)

sns.violinplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a2,
    palette=palette_dict,
)


sns.stripplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    size=6,
    alpha=0.2,
    ax=a2,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    ax=a2,
    palette=palette_dict,
)

a2.set_xlabel("")
a2.set_ylabel("")
a2.tick_params(axis="both", which="major", labelsize=12)
a2.spines["top"].set_visible(False)
a2.spines["right"].set_visible(False)


sns.violinplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    hue="mental",
    hue_order=["ON", "OFF", "MB"],
    fill=None,
    inner=None,
    cut=0,
    ax=a3,
    palette=palette_dict,
)

sns.stripplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    hue_order=["ON", "OFF", "MB"],
    hue="mental",
    dodge=True,
    size=6,
    alpha=0.2,
    ax=a3,
    legend=False,
    palette=palette_dict,
)

sns.pointplot(
    data=gs_df_subject_level,
    x="alert",
    y="global_signal_hilbert",
    order=["Alert", "Sleepy"],
    hue="mental",
    hue_order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    dodge=0.54,
    capsize=0.1,
    marker=None,
    legend=False,
    palette=palette_dict,
)

a3.set_xlabel("")
a3.set_ylabel("Global Signal Amplitude (a.u.)", size=11)
a3.tick_params(axis="both", which="major", labelsize=12)
a3.spines["top"].set_visible(False)
a3.spines["right"].set_visible(False)
a3.legend(prop={"size": 12}, loc="upper center")

fig_out_name = (
    GS_FIG_DIR
    / f"figurer_regressGS-{regress_gs}_regressTask-{regress_task}_nROI-{n_roi}_lag-{lag}_gs.svg"
)
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
