# %%
import sys

sys.path.append("../")

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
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
    "MW": pal[1],  # Orange
    "MB": pal[2],  # Green
    "ExAlert": pal[3],
    "Alert": pal[4],  # Red
    "Sleepy": pal[5],  # Purple
    "ExSleepy": pal[6],  # Purple
}

# %%
fig = plt.figure(figsize=(11, 8))
gs = gridspec.GridSpec(2, 8, height_ratios=[1, 1], figure=fig)

mental_prop_ax = fig.add_subplot(gs[0, :4])
alert_prop_ax = fig.add_subplot(gs[0, 4:])
mental_alert_ax = fig.add_subplot(gs[1, :2])
mental_rt_ax = fig.add_subplot(gs[1, 2:5])
alert_rt_ax = fig.add_subplot(gs[1, 5:])

pos = mental_rt_ax.get_position()

mental_pairs = [("ON", "MW"), ("ON", "MB"), ("MW", "MB")]
alert_pairs = [("Sleepy", "Alert")]

#########################################################

mental_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-mental-props.tsv"
)
mental_props_df = pd.read_csv(mental_props_fname, sep="\t")
mental_props_df.replace(
    {"OFFTASK": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

sns.violinplot(
    data=mental_props_df,
    x="mental",
    y="props",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=mental_prop_ax,
    palette=palette_dict,
)

sns.stripplot(
    data=mental_props_df,
    x="mental",
    y="props",
    size=5,
    alpha=0.5,
    ax=mental_prop_ax,
    palette=palette_dict,
)

sns.pointplot(
    data=mental_props_df,
    x="mental",
    y="props",
    order=["ON", "MW", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    ax=mental_prop_ax,
    palette=palette_dict,
)

mental_prop_ax.tick_params(axis="y", which="major", labelsize=14)
mental_prop_ax.tick_params(axis="x", which="major", labelsize=14)

mental_prop_ax.set_yticks(np.linspace(0, 1, 6))
mental_prop_ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
mental_prop_ax.set_ylabel("Mental state frequency (%)", size=14)
mental_prop_ax.set_xlabel("")
mental_prop_ax.spines["top"].set_visible(False)
mental_prop_ax.spines["right"].set_visible(False)
mental_prop_ax.set_ylim(-0.1, 1.2)

x1, x2 = 0, 1
y, h, col = mental_props_df["props"].max() + 0.03, 0.03, "black"
mental_prop_ax.plot([x1, x1, x2 - 0.05, x2 - 0.05], [y, y + h, y + h, y], lw=1.5, c=col)
mental_prop_ax.text(
    (x1 + x2 - 0.05) * 0.5,
    y + h,
    "1.81e-1",
    ha="center",
    va="bottom",
    color=col,
    size=14,
)

x1, x2 = 1, 2
y, h, col = mental_props_df["props"].max() + 0.03, 0.03, "black"
mental_prop_ax.plot([x1 + 0.05, x1 + 0.05, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
mental_prop_ax.text(
    (x1 + 0.05 + x2) * 0.5,
    y + h,
    "1.15e-6",
    ha="center",
    va="bottom",
    color=col,
    size=14,
)

x1, x2 = 0, 2
y, h, col = mental_props_df["props"].max() + 0.13, 0.03, "black"
mental_prop_ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
mental_prop_ax.text(
    (x1 + x2) * 0.5, y + h, "9.95e-10", ha="center", va="bottom", color=col, size=14
)

#########################################################

alert_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-alert-props.tsv"
)
alert_props_df = pd.read_csv(alert_props_fname, sep="\t")

sns.violinplot(
    data=alert_props_df,
    x="alert",
    y="props",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=alert_prop_ax,
    palette=palette_dict,
)

sns.stripplot(
    data=alert_props_df,
    x="alert",
    y="props",
    size=5,
    alpha=0.5,
    ax=alert_prop_ax,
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
    ax=alert_prop_ax,
    palette=palette_dict,
)

alert_prop_ax.tick_params(axis="y", which="major", labelsize=14)
alert_prop_ax.tick_params(axis="x", which="major", labelsize=14)
alert_prop_ax.set_yticks(np.linspace(0, 1, 6))
alert_prop_ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
alert_prop_ax.set_ylabel("Alertness level frequency (%)", size=14)
alert_prop_ax.set_xlabel("")
alert_prop_ax.spines["top"].set_visible(False)
alert_prop_ax.spines["right"].set_visible(False)
alert_prop_ax.set_ylim(-0.1, 1.2)

x1, x2 = 0, 1
y, h, col = alert_props_df["props"].max() + 0.03, 0.03, "black"
alert_prop_ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
alert_prop_ax.text(
    (x1 + x2) * 0.5, y + h, "4.27e-2", ha="center", va="bottom", color=col, size=14
)


#########################################################

mental_alerts_odds_fname = (
    behav_dir / "results" / "results_all-subjects_mental-alert.tsv"
)
mental_alerts_odds_df = pd.read_csv(mental_alerts_odds_fname, sep="\t")
mental_alerts_odds_df[["state", "vigilance"]] = mental_alerts_odds_df[
    "contrast"
].str.split(":", expand=True)

mental_alerts_odds_df.replace(
    {"OFFTASK ": "MW", "ONTASK ": "ON", "MINDBLANK ": "MB"}, inplace=True
)


mental_alert_ax.errorbar(
    mental_alerts_odds_df["state"],
    mental_alerts_odds_df["odds.ratio"],
    yerr=[
        mental_alerts_odds_df["odds.ratio"] - mental_alerts_odds_df["asymp.LCL"],
        mental_alerts_odds_df["asymp.UCL"] - mental_alerts_odds_df["odds.ratio"],
    ],
    fmt="o",
    capsize=5,
    color="black",
)
mental_alert_ax.axhline(y=1, linestyle="--", color="red")
mental_alert_ax.tick_params(axis="y", which="major", labelsize=14)
mental_alert_ax.tick_params(axis="x", which="major", labelsize=14)
mental_alert_ax.set_ylabel(
    "Odds Ratio across perceived vigilance",
    size=14,
)
mental_alert_ax.set_xlabel("")
mental_alert_ax.spines["top"].set_visible(False)
mental_alert_ax.spines["right"].set_visible(False)

##################################################################################
rt_fname = behav_dir / "results" / "dataframe_all-subjects_behavioral.tsv"
rt_df = pd.read_csv(rt_fname, sep="\t")
rt_df.replace(
    {
        "NORECALL": "MB",
        "OFFTASK": "MW",
        "ONTASK": "ON",
        "MINDBLANK": "MB",
        "ExSleepy": "Sleepy",
        "ExAlert": "Alert",
    },
    inplace=True,
)
rt_df_subject_level = rt_df.groupby(["subj_id", "mental"])["rt"].mean().reset_index()

sns.violinplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "MW", "MB"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=mental_rt_ax,
    palette=palette_dict,
)

sns.stripplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "MW", "MB"],
    jitter=0.3,
    size=5,
    alpha=0.5,
    ax=mental_rt_ax,
    palette=palette_dict,
)

sns.pointplot(
    data=rt_df_subject_level,
    x="mental",
    y="rt",
    order=["ON", "MW", "MB"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    ax=mental_rt_ax,
    palette=palette_dict,
)
mental_rt_ax.set_ylim(0, 7)
mental_rt_ax.tick_params(axis="y", which="major", labelsize=14)
mental_rt_ax.tick_params(axis="x", which="major", labelsize=14)
mental_rt_ax.set_ylabel(
    r"Reaction Time $(\Delta(\mathrm{report} - \mathrm{probe}))$ (s)", size=14
)
mental_rt_ax.set_xlabel("")
mental_rt_ax.spines["top"].set_visible(False)
mental_rt_ax.spines["right"].set_visible(False)

x1, x2 = 0, 1
y, h, col = rt_df_subject_level["rt"].max() + 0.2, 0.2, "black"
mental_rt_ax.plot([x1, x1, x2 - 0.05, x2 - 0.05], [y, y + h, y + h, y], lw=1.5, c=col)
mental_rt_ax.text(
    (x1 + x2 - 0.05) * 0.5,
    y + h,
    "2.13e-1",
    ha="center",
    va="bottom",
    color=col,
    size=14,
)

x1, x2 = 1, 2
y, h, col = rt_df_subject_level["rt"].max() + 0.2, 0.2, "black"
mental_rt_ax.plot([x1 + 0.05, x1 + 0.05, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
mental_rt_ax.text(
    (x1 + 0.05 + x2) * 0.5,
    y + h,
    "3.21e-10",
    ha="center",
    va="bottom",
    color=col,
    size=14,
)

x1, x2 = 0, 2
y, h, col = rt_df_subject_level["rt"].max() + 0.8, 0.2, "black"
mental_rt_ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
mental_rt_ax.text(
    (x1 + x2) * 0.5, y + h, "3.55e-12", ha="center", va="bottom", color=col, size=14
)


###########################################################################

rt_fname = behav_dir / "results" / "dataframe_all-subjects_behavioral.tsv"
rt_df = pd.read_csv(rt_fname, sep="\t")
rt_df.replace(
    {
        "NORECALL": "MB",
        "OFFTASK": "MW",
        "ONTASK": "ON",
        "MINDBLANK": "MB",
        "ExSleepy": "Sleepy",
        "ExAlert": "Alert",
    },
    inplace=True,
)

rt_df_subject_level = rt_df.groupby(["subj_id", "alert"])["rt"].mean().reset_index()

sns.violinplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Sleepy", "Alert"],
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=alert_rt_ax,
    palette=palette_dict,
)

sns.stripplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Sleepy", "Alert"],
    jitter=0.3,
    size=5,
    alpha=0.5,
    ax=alert_rt_ax,
    palette=palette_dict,
)

sns.pointplot(
    data=rt_df_subject_level,
    x="alert",
    y="rt",
    order=["Sleepy", "Alert"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.3,
    marker=None,
    legend=False,
    ax=alert_rt_ax,
    palette=palette_dict,
)

x1, x2 = 0, 1
y, h, col = rt_df_subject_level["rt"].max() + 0.2, 0.2, "black"
alert_rt_ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
alert_rt_ax.text(
    (x1 + x2) * 0.5, y + h, "1.31e-1", ha="center", va="bottom", color=col, size=14
)


alert_rt_ax.set_ylim(0, 7)
alert_rt_ax.tick_params(axis="y", which="major", labelsize=14)
alert_rt_ax.tick_params(axis="x", which="major", labelsize=14)
alert_rt_ax.set_ylabel("")
alert_rt_ax.set_xlabel("")
alert_rt_ax.spines["top"].set_visible(False)
alert_rt_ax.spines["right"].set_visible(False)

##################################################################################

# Separate positions for top-left annotations
axes_labels_positions = [
    (mental_prop_ax, "a)", 1.05),
    (alert_prop_ax, "b)", 1.05),
    (mental_alert_ax, "c)", 1.10),  # slightly higher
    (mental_rt_ax, "d)", 1.10),  # slightly higher
    (alert_rt_ax, "e)", 1.10),  # slightly higher
]

for ax, label, y_pos in axes_labels_positions:
    ax.text(
        -0.01,
        y_pos,
        label,
        transform=ax.transAxes,
        fontsize=20,
        va="top",
        ha="right",
    )

fig.tight_layout()

fig_out_name = behav_fig_dir / "figure_02.svg"
fig.savefig(fig_out_name, format="svg", dpi=300)

##################################################################################

# %%
f, a = plt.subplots(figsize=(10, 8))

mental_props_fname = (
    behav_dir / "results" / "dataframe_all-subjects_descriptive-mental-props.tsv"
)
mental_props_df = pd.read_csv(mental_props_fname, sep="\t")
mental_props_df.replace(
    {"OFFTASK": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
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
    order=["ON", "MW", "MB"],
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
    {"OFFTASK": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
)

f, a = plt.subplots(figsize=(10, 8))
sns.violinplot(
    data=mental_alerts_props_df,
    x="alert",
    y="props",
    hue="mental",
    fill=None,
    inner=None,
    cut=0,
    legend=False,
    ax=a,
    palette=palette_dict,
)

sns.stripplot(
    data=mental_alerts_props_df,
    x="alert",
    y="props",
    hue="mental",
    size=10,
    alpha=0.5,
    dodge=True,
    ax=a,
    palette=palette_dict,
)

sns.pointplot(
    data=mental_alerts_props_df,
    x="alert",
    y="props",
    hue="mental",
    order=["Alert", "Sleepy"],
    errorbar=("ci", 95),
    estimator="median",
    linestyle="none",
    capsize=0.1,
    marker=None,
    legend=False,
    dodge=0.53,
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
a.legend(prop={"size": 22})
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
        "OFFTASK": "MW",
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
    order=["ON", "MW", "MB"],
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
    order=["ON", "MW", "MB"],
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
    order=["ON", "MW", "MB"],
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
