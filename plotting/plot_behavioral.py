# %%
import sys

sys.path.append("../")

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from lib.constants import BEHAV_FIG_DIR, BEHAV_DIR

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
BEHAV_FIG_DIR.mkdir(exist_ok=True, parents=True)

# %%
mental_props_fname = (
    BEHAV_DIR / "results" / "dataframe_all-subjects_descriptive-mental-props.tsv"
)
mental_props_df = pd.read_csv(mental_props_fname, sep="\t")
mental_props_df.replace(
    {"OFFTASK": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

f = plt.figure(figsize=(10, 8))
gs = f.add_gridspec(3, 1, height_ratios=[2, 1, 1])

a1 = f.add_subplot(gs[:2, 0])
sns.kdeplot(
    data=mental_props_df,
    x="props",
    hue="mental",
    ax=a1,
    fill=True,
    legend=True,
    palette=palette_dict,
)

a1.set_xlabel("")
a1.set_ylabel("Density", size=16)
a1.set_xticks([])
a1.tick_params(axis="y", labelsize=16)
a1.legend(labels=["MB", "OFF", "ON"], prop={"size": 16})
a1.set_xlim(-0.1, 1.3)

a1.spines["top"].set_visible(False)
a1.spines["right"].set_visible(False)

a2 = f.add_subplot(gs[2, 0])
sns.boxplot(
    data=mental_props_df,
    x="props",
    y="mental",
    ax=a2,
    fill=None,
    color="black",
    linewidth=2.5,
    palette=palette_dict,
)
sns.stripplot(
    data=mental_props_df,
    x="props",
    y="mental",
    hue="mental",
    ax=a2,
    size=10,
    alpha=0.7,
    jitter=0.3,
    palette=palette_dict,
)
a2.tick_params(axis="both", which="major", labelsize=16)
a2.set_xticks(np.linspace(0, 1, 6))
a2.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a2.set_ylabel("")
a2.set_xlabel("Mental state frequency (%)", size=18)
a2.spines["top"].set_visible(False)
a2.spines["right"].set_visible(False)
a2.set_xlim(-0.1, 1.3)

fig_out_name = BEHAV_FIG_DIR / "figure_mental-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
alert_props_fname = (
    BEHAV_DIR / "results" / "dataframe_all-subjects_descriptive-alert-props.tsv"
)
alert_props_df = pd.read_csv(alert_props_fname, sep="\t")


f = plt.figure(figsize=(10, 8))
gs = f.add_gridspec(3, 1, height_ratios=[2, 1, 1])

a1 = f.add_subplot(gs[:2, 0])
sns.kdeplot(
    data=alert_props_df,
    x="props",
    hue="alert",
    ax=a1,
    fill=True,
    legend=True,
    palette=palette_dict,
)

a1.set_xlabel("")
a1.set_ylabel("Density", size=16)
a1.set_xticks([])
a1.tick_params(axis="y", labelsize=16)
a1.set_xlim(-0.1, 1.3)
a1.legend(labels=["Alert", "Sleepy"], prop={"size": 16})
a1.spines["top"].set_visible(False)
a1.spines["right"].set_visible(False)

a2 = f.add_subplot(gs[2, 0])
sns.boxplot(
    data=alert_props_df,
    x="props",
    y="alert",
    ax=a2,
    fill=None,
    color="black",
    linewidth=2.5,
    palette=palette_dict,
)
sns.stripplot(
    data=alert_props_df,
    x="props",
    y="alert",
    hue="alert",
    ax=a2,
    size=10,
    alpha=0.7,
    jitter=0.3,
    palette=palette_dict,
)
a2.tick_params(axis="both", which="major", labelsize=16)
a2.set_xticks(np.linspace(0, 1, 6))
a2.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a2.set_ylabel("")
a2.set_xlabel("Alertness level frequency (%)", size=18)
a2.spines["top"].set_visible(False)
a2.spines["right"].set_visible(False)
a2.set_xlim(-0.1, 1.3)

fig_out_name = BEHAV_FIG_DIR / "figure_alert-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
mental_alerts_props_fname = (
    BEHAV_DIR / "results" / "dataframe_all-subjects_descriptive-mental-alert-props.tsv"
)
mental_alerts_props_df = pd.read_csv(mental_alerts_props_fname, sep="\t")
mental_alerts_props_df.replace(
    {"OFFTASK": "OFF", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

f, a = plt.subplots(figsize=(10, 8))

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
    dodge=True,
    size=10,
    alpha=0.7,
    ax=a,
    palette=palette_dict,
)

a.set_ylim(-0.1, 1.2)
a.tick_params(axis="both", which="major", labelsize=16)
a.set_yticks(np.linspace(0, 1, 6))
a.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
a.set_ylabel("Mental state frequency (%), stratified by arousal", size=16)
a.set_xlabel("")
a.legend(prop={"size": 16})
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)

fig_out_name = BEHAV_FIG_DIR / "figure_mental-alert-report-frequency.svg"
f.savefig(fig_out_name, format="svg", dpi=300)

# %%
rt_fname = BEHAV_DIR / "results" / "dataframe_all-subjects_behavioral.tsv"
rt_df = pd.read_csv(rt_fname, sep="\t")
rt_df.replace(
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
    alpha=0.7,
    ax=a[0],
    palette=palette_dict,
)

a[0].set_ylim(-0.1, 9)
a[0].tick_params(axis="both", which="major", labelsize=16)
a[0].set_ylabel(
    r"Reaction Time $(\Delta(\mathrm{report} - \mathrm{probe}))$ (s)", size=16
)
a[0].set_xlabel("")
a[0].spines["top"].set_visible(False)
a[0].spines["right"].set_visible(False)


sns.violinplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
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
    order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
    jitter=0.2,
    size=10,
    alpha=0.7,
    ax=a[1],
    palette=palette_dict,
)

a[1].set_ylim(-0.1, 9)
a[1].tick_params(axis="both", which="major", labelsize=16)
a[1].set_ylabel("")
a[1].set_xlabel("")
a[1].spines["top"].set_visible(False)
a[1].spines["right"].set_visible(False)


fig_out_name = BEHAV_FIG_DIR / "figure_mental-alert-rt.svg"
f.savefig(fig_out_name, format="svg", dpi=300)
# %%
