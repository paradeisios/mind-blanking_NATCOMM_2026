# %%
import sys

sys.path.append("../")

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
behav_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "with_subcortical"
    / "behavioral"
)
behav_fig_dir = bids_dir / "derivatives" / "archive" / "figures" / "behavioral"
behav_fig_dir.mkdir(parents=True, exist_ok=True)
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
f, a = plt.subplots(figsize=(10, 8))

mental_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-mental-props.tsv"
)
mental_props_df = pd.read_csv(mental_props_fname, sep="\t")
mental_props_df.replace(
    {"OFFTASK": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

f, a = plt.subplots(figsize=(10, 8))
sns.violinplot(
    data=mental_props_df,
    x="mental",
    y="props",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a,
    palette=palette_dict,
)

sns.stripplot(
    data=mental_props_df,
    x="mental",
    y="props",
    size=10,
    alpha=0.5,
    ax=a,
    palette=palette_dict,
)

sns.pointplot(
    data=mental_props_df,
    x="mental",
    y="props",
    order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    ax=a,
    palette=palette_dict,
)

a.tick_params(axis="y", which="major", labelsize=18)
a.tick_params(axis="x", which="major", labelsize=22)

a.set_yticks(np.linspace(0, 1, 6))
a.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a.set_ylabel("Mental state frequency (%)", size=22)
a.set_xlabel("")
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)
a.set_ylim(-0.1, 1.2)

fig_out_name = behav_fig_dir / "figure_mental-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
alert_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-alert-props.tsv"
)
alert_props_df = pd.read_csv(alert_props_fname, sep="\t")

f, a = plt.subplots(figsize=(10, 8))

sns.violinplot(
    data=alert_props_df,
    x="alert",
    y="props",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a,
    palette=palette_dict,
)

sns.stripplot(
    data=alert_props_df,
    x="alert",
    y="props",
    size=10,
    alpha=0.5,
    ax=a,
    palette=palette_dict,
)

sns.pointplot(
    data=alert_props_df,
    x="alert",
    y="props",
    order=["Alert", "Sleepy"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    ax=a,
    palette=palette_dict,
)

a.tick_params(axis="y", which="major", labelsize=18)
a.tick_params(axis="x", which="major", labelsize=22)
a.set_yticks(np.linspace(0, 1, 6))
a.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a.set_ylabel("Alertness level frequency (%)", size=22)
a.set_xlabel("")
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)
a.set_ylim(-0.1, 1.2)
fig_out_name = behav_fig_dir / "figure_alert-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
mental_alerts_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-mental-alert-props.tsv"
)
mental_alerts_props_df = pd.read_csv(mental_alerts_props_fname, sep="\t")
mental_alerts_props_df.replace(
    {"OFFTASK": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

f, a = plt.subplots(figsize=(12, 8))
sns.violinplot(
    data=mental_alerts_props_df,
    x="mental",
    y="props",
    hue="alert",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a,
    palette=palette_dict,
)

sns.stripplot(
    data=mental_alerts_props_df,
    x="mental",
    y="props",
    hue="alert",
    size=10,
    alpha=0.5,
    dodge=True,
    ax=a,
    palette=palette_dict,
)

sns.pointplot(
    data=mental_alerts_props_df,
    x="mental",
    y="props",
    hue="alert",
    order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    dodge=0.4,
    ax=a,
    palette=palette_dict,
)

a.set_ylim(-0.1, 1.2)
a.tick_params(axis="y", which="major", labelsize=18)
a.tick_params(axis="x", which="major", labelsize=22)
a.set_yticks(np.linspace(0, 1, 6))
a.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a.set_ylabel("Mental state frequency ~ alertness (%)", size=22)
a.set_xlabel("")
a.legend(prop={"size": 16})
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)

fig_out_name = behav_fig_dir / "figure_mental-alert-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
rt_fname = behav_dir / "results" / "dataframe_all-subjects_behavioral.tsv"
rt_df = pd.read_csv(rt_fname, sep="\t")
rt_df.replace(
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
rt_df_subject_level = (
    rt_df.groupby(["subj_id", "mental", "alert"])["rt"].mean().reset_index()
)

f, a = plt.subplots(1, 2, figsize=(12, 8))

sns.violinplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "OFF", "MB"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a[0],
    palette=palette_dict,
)

sns.stripplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "OFF", "MB"],
    jitter=0.3,
    size=10,
    alpha=0.5,
    ax=a[0],
    palette=palette_dict,
)

sns.pointplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "OFF", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    ax=a[0],
    palette=palette_dict,
)
a[0].set_ylim(-0.1, 9)
a[0].tick_params(axis="y", which="major", labelsize=18)
a[0].tick_params(axis="x", which="major", labelsize=22)
a[0].set_ylabel(
    r"Reaction Time $(\Delta(\mathrm{report} - \mathrm{probe}))$ (s)", size=22
)
a[0].set_xlabel("")
a[0].spines["top"].set_visible(False)
a[0].spines["right"].set_visible(False)


sns.violinplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Alert", "Sleepy"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a[1],
    palette=palette_dict,
)

sns.stripplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Alert", "Sleepy"],
    jitter=0.2,
    size=10,
    alpha=0.5,
    ax=a[1],
    palette=palette_dict,
)

sns.pointplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Alert", "Sleepy"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    ax=a[1],
    palette=palette_dict,
)
a[1].set_ylim(-0.1, 9)
a[1].set_yticks([])
a[1].set_ylabel("")
a[1].set_xlabel("")
a[1].tick_params(axis="x", which="major", labelsize=22)
a[1].spines["top"].set_visible(False)
a[1].spines["right"].set_visible(False)


fig_out_name = behav_fig_dir / "figure_mental-alert-rt.svg"
f.savefig(fig_out_name, format="svg", dpi=300)
# %%
