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
mental_pairs = list(itertools.combinations(mental_order, 2))

alert_order = ["Alert", "Sleepy"]
alert_pairs = list(itertools.combinations(alert_order, 2))

# %%
# items = ["mental"]  # mental or alert
# metrics = ["cosine", "manhattan", "euclidean"]
# parcels = [100]
# gs_opt = [False]
# fit_events = [True, False]
# clusters = [3, 4, 5, 6, 7]
# lags = [0, 1, 2]

items = ["mental"]  # mental or alert
metrics = ["manhattan"]
parcels = [100]
gs_opt = [False]
fit_events = [False]
clusters = [5]
lags = [2]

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

                    for cluster in clusters:

                        x_lim = (cluster * range_x_axis * 2) + (
                            (cluster + 1) * pad_x_axis
                        )

                        f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

                        for lag in lags:

                            tmp = df.query(
                                "lag==@lag & ncluster==@cluster & parcel==@parcel"
                            )

                            a[lag].set_ylim(-0.1, 2.2)
                            a[lag].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[lag].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[lag].axvline(
                                    plot_center, color="black", linestyle="--"
                                )

                                new_xticks.append(span_start)
                                new_xticks.append(span_end)
                                new_xticks.append(plot_center)

                                tmp_pattern = tmp.query("cluster == @pattern")

                                for jj, pair in enumerate(mental_pairs):

                                    tmp_pattern_contrast = tmp_pattern.query(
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

                                    a[lag].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[lag].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                                    if sign_color == "red":

                                        pval = tmp_pattern_contrast["p.value"].values[0]

                                        if pval > 0:
                                            a[lag].text(
                                                lower + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=12,
                                            )
                                        else:
                                            a[lag].text(
                                                2 * upper + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=8,
                                            )

                            new_xticks = np.array(new_xticks).flatten()
                            a[lag].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"-{np.round(range_x_axis,2)}",
                                    f"{np.round(range_x_axis,2)}",
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[lag].set_xticklabels(
                                new_xticklabs,
                                size=9,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0, 1, 2]
                            a[lag].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
                            new_yticklabs = [
                                x.replace("MINDBLANK", "MB")
                                .replace("OFFTASK", "MW")
                                .replace("ONTASK", "TASK")
                                for x in new_yticklabs
                            ]
                            a[lag].set_yticklabels(new_yticklabs)

                        f.suptitle(
                            f"Metric: {metric.capitalize()}, Cluster: {cluster}, Fit Events: {fit}"
                        )
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}.png",
                            dpi=300,
                        )

#%%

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

cluster = 5

x_lim = (cluster * range_x_axis * 2) + (
    (cluster + 1) * pad_x_axis
)

f, a = plt.subplots(len(lags), 1, figsize=(14, 4))

tmp = df.query(
    "lag==@lag & ncluster==@cluster & parcel==@parcel"
)

a.set_ylim(-0.1, 2.2)
a.set_xlim(0, x_lim)

new_xticks = []

for pattern in range(1, cluster + 1):

    span_start = pad_x_axis + (
        pad_x_axis + 2 * range_x_axis
    ) * (pattern - 1)
    span_end = span_start + (2 * range_x_axis)

    a.axvspan(
        span_start, span_end, color="green", alpha=0.1
    )

    plot_center = np.mean([span_start, span_end])
    a.axvline(
        plot_center, color="black", linestyle="--"
    )

    new_xticks.append(span_start)
    new_xticks.append(span_end)
    new_xticks.append(plot_center)

    tmp_pattern = tmp.query("cluster == @pattern")

    for jj, pair in enumerate(alert_pairs):

        tmp_pattern_contrast = tmp_pattern.query(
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

            if pval < .05 and pval >.01:
                text = "*"
            elif pval < .01 and pval >.001:
                text = "**"
            else:
                text = "***"

            if pval > 0:
                a.text(
                    plot_center + estimate,
                    jj+.03,
                    text,
                    fontsize=12,
                    color="red"
                )
            else:
                a.text(
                    plot_center + estimate,
                    jj+.03,
                    text,
                    fontsize=8,
                    color="red"
                )

new_xticks = np.array(new_xticks).flatten()
a.set_xticks(new_xticks)

if float(new_xticklabs[0])>-1:

    new_xticklabs = [
        [
            f"-{np.round(range_x_axis,2)}",
            f"{np.round(range_x_axis,2)}",
            f"PAT{pattern}",
        ]
        for pattern in range(1, cluster + 1)
    ]
else:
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

# # FIX Y TICKS FORMATTING
# new_yticks = [0, 1, 2]
# a.set_yticks(new_yticks)

# new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
# new_yticklabs = [
#     x.replace("MINDBLANK", "MB")
#     .replace("MINDWANDER", "OFF")
#     .replace("ONTASK", "ON")
#     for x in new_yticklabs
# ]
# a.set_yticklabels(new_yticklabs,size=15)

#FIX Y TICKS FORMATTING
a.set_ylim([-.1,.1])
new_yticks = [0]
a.set_yticks(new_yticks)

new_yticklabs = [f"{x[0]}-{x[1]}".upper() for x in alert_pairs]
new_yticklabs = [
    x.replace("MINDBLANK", "MB")
    .replace("MINDWANDER", "OFF")
    .replace("ONTASK", "ON")
    for x in new_yticklabs
]
a.set_yticklabels(new_yticklabs,size=15)



# %%
for item in ["alert"]:
    for metric in ["manhattan"]:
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

                    for cluster in clusters:

                        x_lim = (cluster * range_x_axis * 2) + (
                            (cluster + 1) * pad_x_axis
                        )

                        f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

                        for lag in lags:

                            tmp = df.query(
                                "lag==@lag & ncluster==@cluster & parcel==@parcel"
                            )

                            a[lag].set_ylim(-0.1, 0.1)
                            a[lag].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[lag].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[lag].axvline(
                                    plot_center, color="black", linestyle="--"
                                )

                                new_xticks.append(span_start)
                                new_xticks.append(span_end)
                                new_xticks.append(plot_center)

                                tmp_pattern = tmp.query("cluster == @pattern")

                                for jj, pair in enumerate(alert_pairs):

                                    tmp_pattern_contrast = tmp_pattern.query(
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

                                    a[lag].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[lag].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                                    # if sign_color == "red":

                                    #     pval = tmp_pattern_contrast["p.value"].values[0]

                                    #     if pval > 0:
                                    #         a[lag].text(
                                    #             lower + plot_center,
                                    #             jj + 0.1,
                                    #             "p={:.0e}".format(pval),
                                    #             fontsize=12,
                                    #         )
                                    #     else:
                                    #         a[lag].text(
                                    #             2 * upper + plot_center,
                                    #             jj + 0.1,
                                    #             "p={:.0e}".format(pval),
                                    #             fontsize=8,
                                    #         )
                                    if sign_color == "red":

                                        pval = tmp_pattern_contrast["p.value"].values[0]

                                        if pval > 0:
                                            a[lag].text(
                                                lower + plot_center,
                                                jj + 0.01,
                                                "p={:.0e}".format(pval),
                                                fontsize=12,
                                            )
                                        else:
                                            a[lag].text(
                                                2 * upper + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=8,
                                            )

                            new_xticks = np.array(new_xticks).flatten()
                            a[lag].set_xticks(new_xticks)

                            if new_xticks[0] < 1:

                                new_xticklabs = [
                                    [
                                        f"-{np.round(range_x_axis,2)}",
                                        f"{np.round(range_x_axis,2)}",
                                        f"PAT{pattern}",
                                    ]
                                    for pattern in range(1, cluster + 1)
                                ]
                            else:
                                new_xticklabs = [
                                    [
                                        f"-{np.round(range_x_axis)}",
                                        f"{np.round(range_x_axis)}",
                                        f"PAT{pattern}",
                                    ]
                                    for pattern in range(1, cluster + 1)
                                ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[lag].set_xticklabels(
                                new_xticklabs,
                                size=9,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0]
                            a[lag].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in alert_pairs]
                            a[lag].set_yticklabels(new_yticklabs)

                        f.suptitle(
                            f"Metric: {metric.capitalize()}, Cluster: {cluster}, Fit Events: {fit}"
                        )
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}.png",
                            dpi=300,
                        )
# %%
for item in items:
    for metric in ["euclidean"]:
        for parcel in parcels:
            for gs in gs_opt:
                for fit in fit_events:

                    file = (
                        distances_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"results_metric_{metric}_{item}_parcel_{parcel}_mortaheb.csv"
                    )

                    df = pd.read_csv(file)

                    range_x_axis = max(
                        np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
                    )
                    pad_x_axis = range_x_axis * 0.4

                    for cluster in clusters:

                        x_lim = (cluster * range_x_axis * 2) + (
                            (cluster + 1) * pad_x_axis
                        )

                        f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

                        for lag in lags:

                            tmp = df.query(
                                "lag==@lag & ncluster==@cluster & parcel==@parcel"
                            )

                            a[lag].set_ylim(-0.1, 2.2)
                            a[lag].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[lag].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[lag].axvline(
                                    plot_center, color="black", linestyle="--"
                                )

                                new_xticks.append(span_start)
                                new_xticks.append(span_end)
                                new_xticks.append(plot_center)

                                tmp_pattern = tmp.query("cluster == @pattern")

                                for jj, pair in enumerate(mental_pairs):

                                    tmp_pattern_contrast = tmp_pattern.query(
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

                                    a[lag].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[lag].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                                    if sign_color == "red":

                                        pval = tmp_pattern_contrast["p.value"].values[0]

                                        if pval > 0:
                                            a[lag].text(
                                                lower + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=12,
                                            )
                                        else:
                                            a[lag].text(
                                                2 * upper + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=8,
                                            )

                            new_xticks = np.array(new_xticks).flatten()
                            a[lag].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"-{np.round(range_x_axis,2)}",
                                    f"{np.round(range_x_axis,2)}",
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[lag].set_xticklabels(
                                new_xticklabs,
                                size=9,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0, 1, 2]
                            a[lag].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
                            new_yticklabs = [
                                x.replace("MINDBLANK", "MB")
                                .replace("MINDWANDER", "MW")
                                .replace("ONTASK", "TASK")
                                for x in new_yticklabs
                            ]
                            a[lag].set_yticklabels(new_yticklabs)

                        f.suptitle(
                            f"Metric: {metric.capitalize()}, Cluster: {cluster}, Fit Events: {fit}"
                        )
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}_mortaheb.png",
                            dpi=300,
                        )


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
                        / f"results_metric_{metric}_{item}_parcel_{parcel}_run2.csv"
                    )

                    df = pd.read_csv(file)

                    range_x_axis = max(
                        np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
                    )
                    pad_x_axis = range_x_axis * 0.4

                    for cluster in clusters:

                        x_lim = (cluster * range_x_axis * 2) + (
                            (cluster + 1) * pad_x_axis
                        )

                        f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

                        for lag in lags:

                            tmp = df.query(
                                "lag==@lag & ncluster==@cluster & parcel==@parcel"
                            )

                            a[lag].set_ylim(-0.1, 2.2)
                            a[lag].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[lag].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[lag].axvline(
                                    plot_center, color="black", linestyle="--"
                                )

                                new_xticks.append(span_start)
                                new_xticks.append(span_end)
                                new_xticks.append(plot_center)

                                tmp_pattern = tmp.query("cluster == @pattern")

                                for jj, pair in enumerate(mental_pairs):

                                    tmp_pattern_contrast = tmp_pattern.query(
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

                                    a[lag].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[lag].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                                    if sign_color == "red":

                                        pval = tmp_pattern_contrast["p.value"].values[0]

                                        if pval > 0:
                                            a[lag].text(
                                                lower + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=12,
                                            )
                                        else:
                                            a[lag].text(
                                                2 * upper + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=8,
                                            )

                            new_xticks = np.array(new_xticks).flatten()
                            a[lag].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"-{np.round(range_x_axis,2)}",
                                    f"{np.round(range_x_axis,2)}",
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[lag].set_xticklabels(
                                new_xticklabs,
                                size=9,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0, 1, 2]
                            a[lag].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
                            new_yticklabs = [
                                x.replace("MINDBLANK", "MB")
                                .replace("MINDWANDER", "MW")
                                .replace("ONTASK", "TASK")
                                for x in new_yticklabs
                            ]
                            a[lag].set_yticklabels(new_yticklabs)

                        f.suptitle(
                            f"Metric: {metric.capitalize()}, Cluster: {cluster}, Fit Events: {fit}"
                        )
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}_run2.png",
                            dpi=300,
                        )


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
                        / f"results_metric_{metric}_{item}_parcel_{parcel}_run3.csv"
                    )

                    df = pd.read_csv(file)

                    range_x_axis = max(
                        np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
                    )
                    pad_x_axis = range_x_axis * 0.4

                    for cluster in clusters:

                        x_lim = (cluster * range_x_axis * 2) + (
                            (cluster + 1) * pad_x_axis
                        )

                        f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

                        for lag in lags:

                            tmp = df.query(
                                "lag==@lag & ncluster==@cluster & parcel==@parcel"
                            )

                            a[lag].set_ylim(-0.1, 2.2)
                            a[lag].set_xlim(0, x_lim)

                            new_xticks = []

                            for pattern in range(1, cluster + 1):

                                span_start = pad_x_axis + (
                                    pad_x_axis + 2 * range_x_axis
                                ) * (pattern - 1)
                                span_end = span_start + (2 * range_x_axis)

                                a[lag].axvspan(
                                    span_start, span_end, color="green", alpha=0.1
                                )

                                plot_center = np.mean([span_start, span_end])
                                a[lag].axvline(
                                    plot_center, color="black", linestyle="--"
                                )

                                new_xticks.append(span_start)
                                new_xticks.append(span_end)
                                new_xticks.append(plot_center)

                                tmp_pattern = tmp.query("cluster == @pattern")

                                for jj, pair in enumerate(mental_pairs):

                                    tmp_pattern_contrast = tmp_pattern.query(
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

                                    a[lag].plot(
                                        [plot_center + lower, plot_center + upper],
                                        [jj, jj],
                                        color=sign_color,
                                    )
                                    a[lag].scatter(
                                        plot_center + estimate,
                                        jj,
                                        color=sign_color,
                                        s=20,
                                    )

                                    if sign_color == "red":

                                        pval = tmp_pattern_contrast["p.value"].values[0]

                                        if pval > 0:
                                            a[lag].text(
                                                lower + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=12,
                                            )
                                        else:
                                            a[lag].text(
                                                2 * upper + plot_center,
                                                jj + 0.1,
                                                "p={:.0e}".format(pval),
                                                fontsize=8,
                                            )

                            new_xticks = np.array(new_xticks).flatten()
                            a[lag].set_xticks(new_xticks)

                            new_xticklabs = [
                                [
                                    f"-{np.round(range_x_axis,2)}",
                                    f"{np.round(range_x_axis,2)}",
                                    f"PAT{pattern}",
                                ]
                                for pattern in range(1, cluster + 1)
                            ]
                            new_xticklabs = np.array(new_xticklabs).flatten()
                            a[lag].set_xticklabels(
                                new_xticklabs,
                                size=9,
                            )

                            # FIX Y TICKS FORMATTING
                            new_yticks = [0, 1, 2]
                            a[lag].set_yticks(new_yticks)

                            new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
                            new_yticklabs = [
                                x.replace("MINDBLANK", "MB")
                                .replace("MINDWANDER", "MW")
                                .replace("ONTASK", "TASK")
                                for x in new_yticklabs
                            ]
                            a[lag].set_yticklabels(new_yticklabs)

                        f.suptitle(
                            f"Metric: {metric.capitalize()}, Cluster: {cluster}, Fit Events: {fit}"
                        )
                        plt.tight_layout()

                        f.savefig(
                            distances_dir
                            / f"item_{item}_metric_{metric}_parcel_{parcel}_gs_{gs}_fit_{fit}_cluster_{cluster}_run3.png",
                            dpi=300,
                        )


# %%
#%%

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

cluster = 6

x_lim = (cluster * range_x_axis * 2) + (
    (cluster + 1) * pad_x_axis
)

f, a = plt.subplots(len(lags), 1, figsize=(14,3))

tmp = df.query(
    "lag==@lag & ncluster==@cluster & parcel==@parcel"
)

a.set_ylim(-0.1, 2.2)
a.set_xlim(0, x_lim)

new_xticks = []

for pattern in range(1, cluster + 1):

    span_start = pad_x_axis + (
        pad_x_axis + 2 * range_x_axis
    ) * (pattern - 1)
    span_end = span_start + (2 * range_x_axis)

    a.axvspan(
        span_start, span_end, color="green", alpha=0.1
    )

    plot_center = np.mean([span_start, span_end])
    a.axvline(
        plot_center, color="black", linestyle="--"
    )

    new_xticks.append(span_start)
    new_xticks.append(span_end)
    new_xticks.append(plot_center)

    tmp_pattern = tmp.query("cluster == @pattern")

    for jj, pair in enumerate(mental_pairs):

        tmp_pattern_contrast = tmp_pattern.query(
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

            if pval < .05 and pval >.01:
                text = "*"
            elif pval < .01 and pval >.001:
                text = "**"
            else:
                text = "***"

            if pval > 0:
                a.text(
                    plot_center + estimate - .1,
                    jj+.03,
                    text,
                    fontsize=12,
                    color="red"
                )
            else:
                a.text(
                    plot_center + estimate - .1,
                    jj+.03,
                    text,
                    fontsize=8,
                    color="red"
                )

new_xticks = np.array(new_xticks).flatten()
a.set_xticks(new_xticks)

new_xticklabs = [
    [
        f"-{np.round(range_x_axis,1)}".replace('0',""),
        f"{np.round(range_x_axis,1)}".replace('0',""),
        f"PAT{pattern}",
    ]
    for pattern in range(1, cluster + 1)
]
new_xticklabs = np.array(new_xticklabs).flatten()
a.set_xticklabels(
    new_xticklabs,
    size=12,
)

# FIX Y TICKS FORMATTING
new_yticks = [0, 1, 2]
a.set_yticks(new_yticks)

new_yticklabs = [f"{x[0]}-{x[1]}" for x in mental_pairs]
new_yticklabs = [
    x.replace("MINDBLANK", "MB")
    .replace("MINDWANDER", "MW")
    .replace("ONTASK", "TASK")
    for x in new_yticklabs
]
a.set_yticklabels(new_yticklabs,size=12,)

# %%

file = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_metric_{metric}_alert_parcel_{parcel}.csv"
)

df = pd.read_csv(file)

range_x_axis = max(
    np.abs([df["asymp.LCL"].min(), df["asymp.UCL"].max()])
)
pad_x_axis = range_x_axis * 0.4

cluster = 6

x_lim = (cluster * range_x_axis * 2) + (
    (cluster + 1) * pad_x_axis
)

f, a = plt.subplots(len(lags), 1, figsize=(14,4))

tmp = df.query(
    "lag==@lag & ncluster==@cluster & parcel==@parcel"
)

a.set_ylim(-0.1, .1)
a.set_xlim(0, x_lim)

new_xticks = []

for pattern in range(1, cluster + 1):

    span_start = pad_x_axis + (
        pad_x_axis + 2 * range_x_axis
    ) * (pattern - 1)
    span_end = span_start + (2 * range_x_axis)

    a.axvspan(
        span_start, span_end, color="green", alpha=0.1
    )

    plot_center = np.mean([span_start, span_end])
    a.axvline(
        plot_center, color="black", linestyle="--"
    )

    new_xticks.append(span_start)
    new_xticks.append(span_end)
    new_xticks.append(plot_center)

    tmp_pattern = tmp.query("cluster == @pattern")

    for jj, pair in enumerate(alert_pairs):

        tmp_pattern_contrast = tmp_pattern.query(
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

            if pval < .05 and pval >.01:
                text = "*"
            elif pval < .01 and pval >.001:
                text = "**"
            else:
                text = "***"

            if pval > 0:
                a.text(
                    plot_center + estimate - .2,
                    jj+.01,
                    text,
                    fontsize=12,
                    color="red"
                )
            else:
                a.text(
                    plot_center + estimate - .2,
                    jj+.01,
                    text,
                    fontsize=8,
                    color="red"
                )

new_xticks = np.array(new_xticks).flatten()
a.set_xticks(new_xticks)

new_xticklabs = [
    [
        f"-{np.round(range_x_axis,1)}".replace('0',""),
        f"{np.round(range_x_axis,1)}".replace('0',""),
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
new_yticks = [0]
a.set_yticks(new_yticks)

new_yticklabs = [f"{x[0]}-{x[1]}".upper() for x in alert_pairs]
a.set_yticklabels(new_yticklabs,size=14,)
# %%
