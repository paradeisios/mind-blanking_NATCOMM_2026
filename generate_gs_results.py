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
from statannotations.Annotator import Annotator

from utils.lists.list_fit import *
from utils.lists.list_gs import *
from utils.lists.list_lags import *
from utils.lists.list_parcel import *

# %%


def flip_substring_pairs(row):
    text = row[pair_col]
    for pair in allowed_pairs:
        if pair in text:
            # Swap the order in the substring
            parts = pair.split(" - ")
            flipped_pair = f"{parts[1]} - {parts[0]}"
            text = text.replace(pair, flipped_pair)

            # Flip numeric values
            for col in num_cols:
                row[col] = -row[col]
    row[pair_col] = text
    return row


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
    "MW": pal[1],  # Orange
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
gs_df.replace({"MINDWANDER": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True)

res_fname = (
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"results_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)

res_df = pd.read_csv(res_fname)
replace_dict = {"MINDWANDER": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}

res_df[res_df.select_dtypes("object").columns] = res_df.select_dtypes("object").replace(
    replace_dict, regex=True
)

# Column containing the pairwise names
pair_col = "contrast"  # replace with your actual column name
num_cols = ["estimate", "asymp.LCL", "asymp.UCL"]

# Define the allowed pairs
allowed_pairs = ["ON - MW", "ON - MB", "MW - MB"]

res_df = res_df.apply(flip_substring_pairs, axis=1).iloc[:10]

res_df["color"] = res_df["p.value"].apply(lambda p: "red" if p < 0.05 else "grey")
res_df["y"] = range(res_df.shape[0], 0, -1)

# %%
f, a = plt.subplots(
    3,
    figsize=(6, 4),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1, 6]},
)

slices = [res_df.iloc[:3], res_df.iloc[3:4], res_df.iloc[4:]]

for i, (ax, df_slice) in enumerate(zip(a, slices)):
    # Vertical line at 0
    ax.axvline(
        x=0,
        linestyle="--",
        color="black",
        lw=1.5,
    )

    # Scatter points
    sns.scatterplot(
        data=df_slice,
        x="estimate",
        y="y",
        ax=ax,
        hue="color",
        s=70,
        zorder=3,
        palette={"red": "red", "grey": "grey"},
        legend=False,
    )

    # Horizontal CI lines
    ax.hlines(
        y=df_slice["y"].values,
        xmin=df_slice["asymp.LCL"].values,
        xmax=df_slice["asymp.UCL"].values,
        colors=df_slice["color"],
        lw=2,
    )

    # Y-axis
    ax.set_yticks(df_slice["y"].values)
    ax.set_yticklabels([x.replace(" ", "") for x in df_slice["contrast"].values])
    ax.set_ylabel("")

    # Tick params and title
    ax.tick_params(axis="both", which="major", labelsize=12)

    # Remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# X-axis label for the bottom subplot
a[-1].set_xlabel("Marginal mean contrast", fontsize=14)

plt.tight_layout()


# %%
f, a = plt.subplots(figsize=(5,5))

a.axvline(x=0, linestyle="--", color="black")

sns.scatterplot(
    data=res_df,
    x="estimate",
    y="y",
    ax=a,
    hue="color",
    s=70,
    zorder=3,
    palette={"red": "red", "grey": "grey"},
    legend=False,
)

a.hlines(
    y=res_df["y"].values,
    xmin=res_df["asymp.LCL"].values,
    xmax=res_df["asymp.UCL"].values,
    colors=res_df["color"],
)


a.tick_params(axis="both", which="major", labelsize=14)

a.set_yticks(range(res_df.shape[0], 0, -1))
a.set_yticklabels([x.replace(" ", "") for x in res_df["contrast"].values])
a.set_ylabel("")
a.set_xlabel("GS amplitude marginal mean contrast", fontsize=14)
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)

# Define shaded regions with colors
a.axhspan(ymin=0.5, ymax=3.5, color="lightblue", alpha=0.4)  # first group
a.axhspan(ymin=3.5,ymax=6.5, color="lightsteelblue", alpha=0.4)  # first group

a.axhspan(ymin=6.5, ymax=7.5, color="lightpink", alpha=0.4)
a.axhspan(ymin=7.5, ymax=res_df["y"].max() + 0.5, color="mistyrose", alpha=0.4)

# %%


# %%
res_df = res_df.reset_index(drop=True)
res_df["y"] = range(res_df.shape[0])  # x-axis positions
res_df["y_flipped"] = res_df.shape[0] - 1 - res_df["y"]

f, a = plt.subplots(figsize=(8, 3))

# Horizontal line at zero
a.axhline(y=0, linestyle="--", color="black", lw=1.7)

# Define shaded regions with colors
a.axvspan(xmin=-0.5, xmax=2.5, color="lightblue", alpha=0.3)  # first group
a.axvspan(xmin=2.5, xmax=3.5, color="lightsteelblue", alpha=0.3)  # first group

a.axvspan(xmin=3.5, xmax=6.5, color="lightpink", alpha=0.3)
a.axvspan(xmin=6.5, xmax=res_df["y_flipped"].max() + 0.5, color="mistyrose", alpha=0.3)
# Titles at the top of the plot (in axes coordinates)
a.text(
    x=(-0.5 + 3.5) / 2,
    y=0.26,
    s="Main Effects",
    ha="center",
    va="bottom",
    fontsize=14,
    transform=a.transData,
)
a.text(
    x=(3.5 + res_df["y_flipped"].max() + 0.5) / 2,
    y=0.26,
    s="Simple effects by vigilance",
    ha="center",
    va="bottom",
    fontsize=14,
    transform=a.transData,
)


# Scatter points
sns.scatterplot(
    data=res_df,
    x="y_flipped",
    y="estimate",
    ax=a,
    hue="color",
    s=70,
    zorder=3,
    palette={"red": "red", "grey": "grey"},
    legend=False,
)

# Vertical lines (CI)
a.vlines(
    x=res_df["y_flipped"].values,
    ymin=res_df["asymp.LCL"].values,
    ymax=res_df["asymp.UCL"].values,
    colors=res_df["color"],
    lw=2,
)

# Tick and label formatting
a.tick_params(axis="y", which="major", labelsize=14)
a.tick_params(axis="x", which="major", labelsize=12)

# X-axis labels
a.set_xticks(res_df["y"].values)
a.set_xticklabels(
    [x.replace(" ", "") for x in res_df["contrast"].values], rotation=30, ha="right"
)

a.set_xlabel("")
a.set_ylabel("GS marginal mean contrast", fontsize=14)

# Remove top and right spines
a.spines["top"].set_visible(False)
a.spines["right"].set_visible(False)

# %%
# %%


mental_estimate_df = pd.DataFrame(
    {
        "mental_state": ["ON", "MW", "MB"],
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
            "MW-ON",
            "MB-ON",
            "MB-MW",
            "Sleepy-Alert",
            "Sleepy:MW-ON",
            "Sleepy:MB-ON",
            "Sleepy:MB-MW",
            "Alert:MW-ON",
            "Alert:MB-ON",
            "Alert:MB-MW",
        ],
        "estimate": np.array(
            [
                -0.00287816707986007,
                -0.0854529154720263,
                -0.0825747483921662,
                -0.124386875807617,
                0.0441423771804537,
                -0.0419538377798716,
                -0.0860962149603253,
                -0.0498987113401738,
                -0.128951993164181,
                -0.0790532818240072,
            ]
        )
        * -1,
        "asymp.LCL": np.array(
            [
                -0.0444859166002019,
                -0.15325300784495,
                -0.149081384107677,
                -0.0816874874600658,
                -0.0195615177482106,
                -0.118819427618594,
                -0.152001856883851,
                -0.0997745797068974,
                -0.239858004483162,
                -0.194319798710535,
            ]
        )
        * -1,
        "asymp.UCL": np.array(
            [
                0.0387295824404817,
                -0.0176528230991023,
                -0.0160681126766556,
                -0.167086264155168,
                0.107846272109118,
                0.0349117520588508,
                -0.0201905730367994,
                -2.28429734502114e-05,
                -0.0180459818452002,
                0.0362132350625205,
            ]
        )
        * -1,
        "p.value": [
            0.86847116982793,
            0.0044326655448927,
            0.0044326655448927,
            1.13283007367468e-08,
            0.145715458602318,
            0.191330646961817,
            0.00529098667121092,
            0.0249253649299106,
            0.0161320483492176,
            0.100618164453131,
        ],
    }
).round(3)

# %%
f = plt.figure(figsize=(12, 4))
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
    "order": ["ON", "MW", "MB"],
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

# sns.scatterplot(
#     data=mental_estimate_df,
#     x="mental_state",
#     y="response",
#     hue="mental_state",
#     s=50,
#     zorder=3,
#     ax=a[0],
#     palette=palette_dict,
#     legend=False,
# )

# for idx, row in mental_estimate_df.iterrows():
#     a[0].vlines(
#         x=row["mental_state"],
#         ymin=row["asymp.LCL"],
#         ymax=row["asymp.UCL"],
#         colors=palette_dict.get(row["mental_state"], "gray"),
#         linestyle="-",
#         lw=4,
#     )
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

# sns.scatterplot(
#     data=alert_estimate_df,
#     x="alert_state",
#     y="response",
#     hue="alert_state",
#     s=50,
#     zorder=3,
#     ax=a[1],
#     palette=palette_dict,
#     legend=False,
# )

# for idx, row in alert_estimate_df.iterrows():
#     a[1].vlines(
#         x=row["alert_state"],
#         ymin=row["asymp.LCL"],
#         ymax=row["asymp.UCL"],
#         colors=palette_dict.get(row["alert_state"], "gray"),
#         linestyle="-",
#         lw=4,
#     )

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

a[0].tick_params(axis="y", which="major", labelsize=12)
a[0].tick_params(axis="x", which="major", labelsize=14)
a[1].tick_params(axis="x", which="major", labelsize=14)
a[2].tick_params(axis="x", which="major", labelsize=14)

a[0].set_title("a) Main Effects: Mental States", fontsize=14)
a[1].set_title("b) Main Effects:  Vigilance", fontsize=14)
a[2].set_title("c) Main and Simple Contrasts", fontsize=14)

a[0].set_ylabel("Global Signal Amplitude (a.u.)", size=14)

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
a[2].set_xlabel("Marginal mean contrast", fontsize=14)
a[2].spines["top"].set_visible(False)
a[2].spines["right"].set_visible(False)

pos0 = a0.get_position()  # [x0, y0, width, height]

# Increase width of a0 slightly so its right edge moves closer to a1
new_width = pos0.width + 0.03  # tweak as needed
a0.set_position([pos0.x0, pos0.y0, new_width, pos0.height])

f.tight_layout()
# fig_out_name = gs_fig_dir / "figure_gs.svg"
# f.savefig(fig_out_name, format="svg", dpi=300)

# %%
####################################################################################################
combinations = list(itertools.product([100], gs_opt, fit_opt))

mental_pairs = [("ON", "MW"), ("ON", "MB"), ("MW", "MB")]
alert_pairs = [("Sleepy", "Alert")]


for parcel, gs, fit in combinations:

    gs = True if gs == "yes" else False
    fit = True if fit == "yes" else False

    f, a = plt.subplots(3, 2, figsize=(8, 10), sharey=True)
    plt.subplots_adjust(left=0.1, right=0.95, wspace=0.1)

    for lag in lags:

        # load data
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
            {"MINDWANDER": "MW", "ONTASK": "ON", "MINDBLANK": "MB"}, inplace=True
        )

        # load results
        res_fname = (
            gs_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / "results"
            / f"results_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
        )

        res_df = pd.read_csv(res_fname)
        res_df = res_df.applymap(
            lambda x: (
                x.replace("MINDWANDER", "MW")
                .replace("ONTASK", "ON")
                .replace("MINDBLANK", "MB")
                if isinstance(x, str)
                else x
            )
        )

        mental_plot_dict = {
            "data": data_df.groupby(["subj_ID", "mental_state"])[
                "global_signal_amplitude"
            ]
            .mean()
            .reset_index(),
            "x": "mental_state",
            "y": "global_signal_amplitude",
            "order": ["ON", "MW", "MB"],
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

        annot = Annotator(a[lag, 0], mental_pairs, **mental_plot_dict)
        annot.configure(test=None, loc="outside", text_format="simple")
        annot.set_pvalues(
            [
                res_df.query(f"contrast == '{pair[0]} - {pair[1]}'")["p.value"].values[
                    0
                ]
                for pair in mental_pairs
            ]
        )
        annot.annotate()

        sns.stripplot(
            **mental_plot_dict,
            jitter=0.3,
            size=10,
            alpha=0.5,
            ax=a[lag, 0],
            palette=palette_dict,
        )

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
            **alert_plot_dict,
            jitter=0.3,
            size=10,
            alpha=0.5,
            ax=a[lag, 1],
            palette=palette_dict,
        )

        annot = Annotator(a[lag, 1], alert_pairs, **alert_plot_dict)
        annot.configure(test=None, loc="outside", text_format="simple")
        annot.set_pvalues(
            [
                res_df.query(f"contrast == '{pair[0]} - {pair[1]}'")["p.value"].values[
                    0
                ]
                for pair in alert_pairs
            ]
        )
        annot.annotate()
        a[lag, 0].set_xlabel("")
        a[lag, 0].set_ylabel(f"GSA: Lag {lag}", fontsize=16)
        a[lag, 0].tick_params(axis="both", labelsize=14)

        a[lag, 1].set_xlabel("")
        a[lag, 1].set_ylabel("")
        a[lag, 1].tick_params(axis="both", labelsize=14)

        a[lag, 0].spines["top"].set_visible(False)
        a[lag, 0].spines["right"].set_visible(False)

        a[lag, 1].spines["top"].set_visible(False)
        a[lag, 1].spines["right"].set_visible(False)

    f.suptitle(f"Regress GS: {gs}, Fit Events: {fit}", fontsize=14)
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
gs_df
# %%
grouped = (
    gs_df.groupby(["subj_ID", "alert_state"])["global_signal_amplitude"]
    .mean()
    .reset_index()
)
grouped.pivot(index="subj_ID", columns="alert_state", values="global_signal_amplitude")
