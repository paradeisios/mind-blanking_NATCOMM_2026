# %%
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import numpy as np

from pathlib import Path

import itertools


sns.set_context("talk")
sns.set_palette("colorblind")
state = 2024

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
distances_dir = bids_dir / "derivatives" / "analysis" / "distances"


mental_order = ["MINDBLANK", "MINDWANDER", "ONTASK"]

mental_pairs = [
    ("MINDBLANK", "ONTASK"),
    ("MINDBLANK", "MINDWANDER"),
    ("MINDWANDER", "ONTASK"),
]

alert_order = ["ExAlert", "Alert", "Sleepy", "ExSleepy"]

alert_pairs = [
    ("ExSleepy", "ExAlert"),
    ("Sleepy", "ExAlert"),
    ("ExSleepy", "Alert"),
    ("ExSleepy", "Sleepy"),
    ("Alert", "ExAlert"),
    ("Sleepy", "Alert"),
]
# %%
items = ["mental"]  # mental or alert
metrics = ["cosine", "manhattan", "euclidean"]
parcels = [100]
gs_opt = [False]
fit_events = [False]
clusters = [3, 4, 5, 6, 7]
lags = [0, 1, 2]

# items = ["mental"]  # mental or alert
# metrics = ["manhattan"]
# parcels = [100]
# gs_opt = [False]
# fit_events = [False]
# clusters = [5]
# lags = [2]

# %%
for item in items:

    for metric in metrics:

        for parcel in parcels:

            for gs in gs_opt:

                for fit in fit_events:

                    file = (
                        distances_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"results_metric_{metric}_{item}_parcel_{parcel}.csv"
                    )

                    df = pd.read_csv(file)

                    range_x_axis = max(
                        np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
                    )
                    pad_x_axis = range_x_axis * 0.4

                    for lag in lags:

                        f, a = plt.subplots(len(clusters), 1, figsize=(10, 14))

                        lag_df = df.query("lag==@lag")

                        for ii, cluster in enumerate(clusters):

                            x_lim = (cluster * range_x_axis * 2) + (
                                (cluster + 1) * pad_x_axis
                            )

                            cluster_df = lag_df.query("ncluster==@cluster")

                            a[ii].set_ylim(-0.3, 2.3)
                            a[ii].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[ii].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[ii].axvline(
                                    plot_center, color="black", linestyle="--"
                                )
                                new_xticks.append(plot_center)

                                pattern_df = cluster_df.query("cluster == @pattern")

                                for jj, pair in enumerate(mental_pairs):

                                    tmp_pattern_contrast = pattern_df.query(
                                        "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
                                    )

                                    lower = tmp_pattern_contrast["asymp.LCL"].values[0]
                                    upper = tmp_pattern_contrast["asymp.UCL"].values[0]
                                    estimate = tmp_pattern_contrast["estimate"].values[
                                        0
                                    ]

                                    if (
                                        tmp_pattern_contrast["p.value"].values < 0.05
                                    ) and (
                                        tmp_pattern_contrast["p.anov"].values < 0.05
                                    ):
                                        sign_color = "red"
                                    else:
                                        sign_color = "grey"

                                    a[ii].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[ii].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                            new_xticks = np.array(new_xticks).flatten()
                            a[ii].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[ii].set_xticklabels(
                                new_xticklabs,
                                size=14,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0, 1, 2]
                            a[ii].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
                            new_yticklabs = [
                                x.replace("MINDWANDER", "OFFTASK")
                                for x in new_yticklabs
                            ]
                            a[ii].set_yticklabels(
                                new_yticklabs,
                                size=14,
                            )

                        f.suptitle(f"Metric: {metric.capitalize()}, Lag: {lag}")
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}.png",
                            dpi=300,
                        )

# %%
for item in ["alert"]:

    for metric in metrics:

        for parcel in parcels:

            for gs in gs_opt:

                for fit in fit_events:

                    file = (
                        distances_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"results_metric_{metric}_{item}_parcel_{parcel}_no_reduce.csv"
                    )

                    df = pd.read_csv(file)

                    range_x_axis = max(
                        np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
                    )
                    pad_x_axis = range_x_axis * 0.4

                    for lag in lags:

                        f, a = plt.subplots(len(clusters), 1, figsize=(10, 14))

                        lag_df = df.query("lag==@lag")

                        for ii, cluster in enumerate(clusters):

                            x_lim = (cluster * range_x_axis * 2) + (
                                (cluster + 1) * pad_x_axis
                            )

                            cluster_df = lag_df.query("ncluster==@cluster")

                            a[ii].set_ylim(-0.3, 5.3)
                            a[ii].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[ii].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[ii].axvline(
                                    plot_center, color="black", linestyle="--"
                                )
                                new_xticks.append(plot_center)

                                pattern_df = cluster_df.query("cluster == @pattern")

                                for jj, pair in enumerate(alert_pairs):

                                    sign_flip = False

                                    tmp_pattern_contrast = pattern_df.query(
                                        f"contrast == '{pair[0]} - {pair[1]}'"
                                    )

                                    if tmp_pattern_contrast.empty:
                                        tmp_pattern_contrast = pattern_df.query(
                                            f"contrast == '{pair[1]} - {pair[0]}'"
                                        )
                                        sign_flip = True

                                    if sign_flip:
                                        lower = -tmp_pattern_contrast[
                                            "asymp.UCL"
                                        ].values[0]
                                        upper = -tmp_pattern_contrast[
                                            "asymp.LCL"
                                        ].values[0]
                                        estimate = -tmp_pattern_contrast[
                                            "estimate"
                                        ].values[0]
                                    else:
                                        lower = tmp_pattern_contrast[
                                            "asymp.LCL"
                                        ].values[0]
                                        upper = tmp_pattern_contrast[
                                            "asymp.UCL"
                                        ].values[0]
                                        estimate = tmp_pattern_contrast[
                                            "estimate"
                                        ].values[0]

                                    if (
                                        tmp_pattern_contrast["p.value"].values < 0.05
                                    ) and (
                                        tmp_pattern_contrast["p.anov"].values < 0.05
                                    ):
                                        sign_color = "red"
                                    else:
                                        sign_color = "grey"

                                    a[ii].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[ii].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                            new_xticks = np.array(new_xticks).flatten()
                            a[ii].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[ii].set_xticklabels(
                                new_xticklabs,
                                size=14,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = list(range(len(alert_pairs)))
                            a[ii].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in alert_pairs]
                            a[ii].set_yticklabels(
                                new_yticklabs,
                                size=14,
                            )

                        f.suptitle(f"Metric: {metric.capitalize()}, Lag: {lag}")
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}.png",
                            dpi=300,
                        )

# %%
file = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_metric_{metric}_mental_parcel_{parcel}.csv"
)

df = pd.read_csv(file)

range_x_axis = max(np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()]))
pad_x_axis = range_x_axis * 0.4

cluster = 5

x_lim = (cluster * range_x_axis * 2) + ((cluster + 1) * pad_x_axis)

f, a = plt.subplots(len(lags), 1, figsize=(16, 4))

tmp = df.query("lag==@lag & ncluster==@cluster & parcel==@parcel")

a.set_ylim(-0.1, 2.2)
a.set_xlim(0, x_lim)

new_xticks = []

for pattern in range(1, cluster + 1):

    span_start = pad_x_axis + (pad_x_axis + 2 * range_x_axis) * (pattern - 1)
    span_end = span_start + (2 * range_x_axis)

    a.axvspan(span_start, span_end, color="green", alpha=0.1)

    plot_center = np.mean([span_start, span_end])
    a.axvline(plot_center, color="black", linestyle="--")

    new_xticks.append(span_start)
    new_xticks.append(span_end)
    new_xticks.append(plot_center)

    tmp_pattern = tmp.query("cluster == @pattern")

    for jj, pair in enumerate(mental_pairs):

        tmp_pattern_contrast = tmp_pattern.query(f"contrast == '{pair[0]} - {pair[1]}'")

        if tmp_pattern_contrast.empty:
            break

        lower = tmp_pattern_contrast["asymp.LCL"].values[0]
        upper = tmp_pattern_contrast["asymp.UCL"].values[0]
        estimate = tmp_pattern_contrast["estimate"].values[0]

        if (tmp_pattern_contrast["p.value"].values < 0.05) and (
            tmp_pattern_contrast["p.anov"].values < 0.05
        ):
            sign_color = "red"
        else:
            sign_color = "grey"

        a.plot(
            [plot_center + lower, plot_center + upper],
            [jj, jj],
            color=sign_color,
        )
        a.scatter(
            plot_center + estimate,
            jj,
            color=sign_color,
            s=20,
        )

        if sign_color == "red":

            pval = tmp_pattern_contrast["p.value"].values[0]

            if pval < 0.05 and pval > 0.01:
                text = "*"
            elif pval < 0.01 and pval > 0.001:
                text = "**"
            else:
                text = "***"

            if pval > 0:
                a.text(
                    plot_center + estimate - 0.1,
                    jj + 0.03,
                    text,
                    fontsize=12,
                    color="red",
                )
            else:
                a.text(
                    plot_center + estimate - 0.1,
                    jj + 0.03,
                    text,
                    fontsize=8,
                    color="red",
                )

new_xticks = np.array(new_xticks).flatten()
a.set_xticks(new_xticks)

new_xticklabs = [
    [
        f"-{np.round(range_x_axis).astype(int)}",
        f"{np.round(range_x_axis,1).astype(int)}",
        f"PAT{pattern}",
    ]
    for pattern in range(1, cluster + 1)
]
new_xticklabs = np.array(new_xticklabs).flatten()
a.set_xticklabels(
    new_xticklabs,
    size=14,
)

# FIX Y TICKS FORMATTING
new_yticks = list
a.set_yticks(new_yticks)

new_yticklabs = [
    f"{x[0]} - {x[1]}".replace("MINDWANDER", "OFFTASK") for x in mental_pairs
]

a.set_yticklabels(
    new_yticklabs,
    size=14,
)

# %%

file = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_metric_{metric}_alert_parcel_{parcel}_no_reduce.csv"
)

df = pd.read_csv(file)

range_x_axis = max(np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()]))
pad_x_axis = range_x_axis * 0.4

cluster = 5

x_lim = (cluster * range_x_axis * 2) + ((cluster + 1) * pad_x_axis)

f, a = plt.subplots(len(lags), 1, figsize=(16, 4))

tmp = df.query("lag==@lag & ncluster==@cluster & parcel==@parcel")

a.set_ylim(-0.1, 5.5)
a.set_xlim(0, x_lim)

new_xticks = []

for pattern in range(1, cluster + 1):

    span_start = pad_x_axis + (pad_x_axis + 2 * range_x_axis) * (pattern - 1)
    span_end = span_start + (2 * range_x_axis)

    a.axvspan(span_start, span_end, color="green", alpha=0.1)

    plot_center = np.mean([span_start, span_end])
    a.axvline(plot_center, color="black", linestyle="--")

    new_xticks.append(span_start)
    new_xticks.append(span_end)
    new_xticks.append(plot_center)

    tmp_pattern = tmp.query("cluster == @pattern")

    for jj, pair in enumerate(alert_pairs):

        sign_flip = False

        tmp_pattern_contrast = tmp_pattern.query(f"contrast == '{pair[0]} - {pair[1]}'")

        if tmp_pattern_contrast.empty:
            tmp_pattern_contrast = tmp_pattern.query(
                f"contrast == '{pair[1]} - {pair[0]}'"
            )
            sign_flip = True

        if sign_flip:
            lower = -tmp_pattern_contrast["asymp.UCL"].values[0]
            upper = -tmp_pattern_contrast["asymp.LCL"].values[0]
            estimate = -tmp_pattern_contrast["estimate"].values[0]
        else:
            lower = tmp_pattern_contrast["asymp.LCL"].values[0]
            upper = tmp_pattern_contrast["asymp.UCL"].values[0]
            estimate = tmp_pattern_contrast["estimate"].values[0]

        if (tmp_pattern_contrast["p.value"].values < 0.05) and (
            tmp_pattern_contrast["p.anov"].values < 0.05
        ):
            sign_color = "red"
        else:
            sign_color = "grey"

        a.plot(
            [plot_center + lower, plot_center + upper],
            [jj, jj],
            color=sign_color,
        )
        a.scatter(
            plot_center + estimate,
            jj,
            color=sign_color,
            s=20,
        )

        if sign_color == "red":

            pval = tmp_pattern_contrast["p.value"].values[0]

            if pval < 0.05 and pval > 0.01:
                text = "*"
            elif pval < 0.01 and pval > 0.001:
                text = "**"
            else:
                text = "***"

            if pval > 0:
                a.text(
                    plot_center + estimate - 0.2,
                    jj + 0.01,
                    text,
                    fontsize=12,
                    color="red",
                )
            else:
                a.text(
                    plot_center + estimate - 0.2,
                    jj + 0.01,
                    text,
                    fontsize=8,
                    color="red",
                )

new_xticks = np.array(new_xticks).flatten()
a.set_xticks(new_xticks)

new_xticklabs = [
    [
        f"-{np.round(range_x_axis).astype(int)}",
        f"{np.round(range_x_axis).astype(int)}",
        f"PAT{pattern}",
    ]
    for pattern in range(1, cluster + 1)
]
new_xticklabs = np.array(new_xticklabs).flatten()
a.set_xticklabels(
    new_xticklabs,
    size=14,
)


# FIX Y TICKS FORMATTING
new_yticks = list(range(len(alert_pairs)))
a.set_yticks(new_yticks)

new_yticklabs = [f"{x[0]} - {x[1]}".upper() for x in alert_pairs]
a.set_yticklabels(
    new_yticklabs,
    size=14,
)
# %%
