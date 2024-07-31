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

# %%
parcel = 100
gs = False
fit = True

# %%
item = "mental"  # mental or alert
metric = "cosine_similarity"  # euclidean_distance or cosine_similarity

file = (
    distances_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"results_{metric}_{item}_parcel_{parcel}.csv"
)

df = pd.read_csv(file)
# %%
clusters = [3, 4, 5, 6, 7]
parcels = [100]
lags = [0, 1, 2]


if metric == "cosine_similarity":
    range_x, offset_x = 0.2, 0.5
else:
    range_x, offset_x = 0.02, 0.05

for cluster in clusters:

    f, a = plt.subplots(len(lags), 1, figsize=(10, 14))

    for lag in lags:

        tmp = df.query("lag==@lag & cluster==@cluster & parcel==@parcel")

        for pattern in range(1, cluster + 1):

            plot_offset = pattern * offset_x

            tmp_pattern = tmp.query("centroid == @pattern")
            panova = tmp_pattern["panov"].unique()[0]

            # create the background
            a[lag].axvspan(
                -range_x + plot_offset, range_x + plot_offset, color="green", alpha=0.1
            )
            a[lag].axvline(
                plot_offset,
                color="black",
                linestyle="--",
            )

            # plot the confidence limits

            for jj, pair in enumerate(mental_pairs):
                tmp_pattern_contrast = tmp_pattern.query(
                    "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
                )
                lower = tmp_pattern_contrast["asymp.LCL"].values[0] + plot_offset
                upper = tmp_pattern_contrast["asymp.UCL"].values[0] + plot_offset
                estimate = tmp_pattern_contrast["estimate"].values[0] + plot_offset

                print(lower, upper)

                if (tmp_pattern_contrast["pvalue"].values < 0.05) and (
                    tmp_pattern_contrast["panov"].values < 0.05
                ):
                    color = "red"
                else:
                    color = "grey"

                a[lag].plot([lower, upper], [jj, jj], color=color)
                a[lag].scatter(estimate, jj, color=color, s=20)

                if color == "red":
                    pval = tmp_pattern_contrast["pvalue"].values[0]

                    if tmp_pattern_contrast["estimate"].values[0] > 0:
                        to_add = offset_x / 15
                    else:
                        to_add = -offset_x / 2

                    a[lag].text(
                        estimate + to_add,
                        jj - 0.05,
                        "p = {:.0e}".format(pval),
                        fontsize=12,
                    )

        # FIX  X TICKS FORMATTING
        new_xticks = [
            [
                -range_x + (i * offset_x),
                range_x + (i * offset_x),
                (-range_x + (i * offset_x) + range_x + (i * offset_x)) / 2,
            ]
            for i in range(1, cluster + 1)
        ]
        new_xticks = np.array(new_xticks).flatten()
        a[lag].set_xticks(new_xticks)

        new_xticklabs = [
            [f"-{range_x}", f"{range_x}", f"PAT{pattern}"]
            for pattern in range(1, cluster + 1)
        ]
        new_xticklabs = np.array(new_xticklabs).flatten()
        a[lag].set_xticklabels(new_xticklabs, size=15 - (cluster - 3) * 0.75)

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

        # TITLE
        a[lag].set_title(
            "Metric: {}, Parcel: {}, Lag: {}, Cluster: {}".format(
                metric.replace("_", " ").title(), parcel, lag, cluster
            )
        )

    f.tight_layout()
# %%
