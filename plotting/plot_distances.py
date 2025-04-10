# %%
import sys

sys.path.append("../")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns

from lib.constants import DISTANCES_DIR, DISTANCES_FIG_DIR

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
DISTANCES_FIG_DIR.mkdir(exist_ok=True, parents=True)

# %% main plot params
metric = "manhattan"
k_clusters = 5
distance_from = "gonogo"
parcel = 100
remove_gs = False
remove_task = False
lag = 0

n_roi = parcel + 32

# %%
distance_fname = (
    DISTANCES_DIR
    / "results"
    / f"dataframe_all-subjects_distances_from-{distance_from}_metric-{metric}_k-clusters-{k_clusters}_regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}.tsv"
)
distance_df = pd.read_csv(distance_fname, sep="\t")
# %%
f = plt.figure(figsize=(10, 13))

gs = f.add_gridspec(5, 1)

for k in range(k_clusters):

    tmp_gs = gs[k].subgridspec(1, 2, wspace=0.03, hspace=0.05)
    tmp_ax = tmp_gs.subplots(sharey=True)

    plot_df = distance_df.copy()[[f"P{k+1}","subj_id",f"mental_lag_{lag}",f"alert_lag_{lag}"]]
    plot_df.rename(columns={f"mental_lag_{lag}": "mental", f"alert_lag_{lag}": "alert"},inplace=True)
    plot_df = plot_df.query("mental != 'task' and alert != 'task'")
    plot_df["mental"] = plot_df["mental"].str.split("_",expand=True)[0]
    plot_df["alert"] = plot_df["alert"].str.split("_",expand=True)[0]
    plot_df.replace({"NORECALL": "MB", "MINDWANDER": "OFF", "ONTASK": "ON", "MINDBLANK": "MB",}, inplace=True,)

    # plot mental
    mental_plot_df = plot_df.groupby(["subj_id","mental"])[f"P{k+1}"].mean().reset_index()

    sns.violinplot(
        data=mental_plot_df,
        x="mental",
        y=f"P{k+1}",
        order=["ON", "OFF", "MB"],
        fill=None,
        inner=None,
        cut=0,
        legend=False,
        ax=tmp_ax[0],
        palette=palette_dict,
    )
    sns.stripplot(
        data=mental_plot_df,
        x="mental",
        y=f"P{k+1}",
        order=["ON", "OFF", "MB"],
        size=6,
        alpha=0.2,
        ax=tmp_ax[0],
        palette=palette_dict,
    )

    sns.pointplot(
        data=mental_plot_df,
        x="mental",
        y=f"P{k+1}",
        order=["ON", "OFF", "MB"],
        errorbar=("ci", 95),
        estimator="median",
        linestyle="none",
        capsize=0.3,
        ax=tmp_ax[0],
        marker=None,
        palette=palette_dict,
    )

    # plot alert
    alert_plot_df = plot_df.groupby(["subj_id","alert"])[f"P{k+1}"].mean().reset_index()

    sns.violinplot(
        data=alert_plot_df,
        x="alert",
        y=f"P{k+1}",
        order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
        fill=None,
        inner=None,
        cut=0,
        legend=False,
        ax=tmp_ax[1],
        palette=palette_dict,
    )
    sns.stripplot(
        data=alert_plot_df,
        x="alert",
        y=f"P{k+1}",
        order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
        size=6,
        alpha=0.2,
        ax=tmp_ax[1],
        palette=palette_dict,
    )

    sns.pointplot(
        data=alert_plot_df,
        x="alert",
        y=f"P{k+1}",
        order=["ExAlert", "Alert", "Sleepy", "ExSleepy"],
        errorbar=("ci", 95),
        estimator="median",
        linestyle="none",
        capsize=0.3,
        ax=tmp_ax[1],
        marker=None,
        palette=palette_dict,
    )

    tmp_ax[0].set_ylabel(f"Distance from P{k+1}",fontsize=16)

    tmp_ax[0].set_xlabel("")
    tmp_ax[1].set_xlabel("")


    tmp_ax[0].tick_params(axis="x", labelsize=16)
    tmp_ax[1].tick_params(axis="x", labelsize=16)
    
    tmp_ax[0].yaxis.set_major_formatter(
    mpl.ticker.FuncFormatter(lambda x, _: f'{x:.1e}'.replace('e+0', 'e').replace('e+', 'e').replace('e0', 'e'))
)

    tmp_ax[0].spines['top'].set_visible(False)
    tmp_ax[0].spines['right'].set_visible(False)

    tmp_ax[1].spines['top'].set_visible(False)
    tmp_ax[1].spines['right'].set_visible(False)

# %%
