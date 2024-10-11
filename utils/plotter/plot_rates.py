# %%
import os

os.chdir("..")

import itertools

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec

import seaborn as sns

import pandas as pd
import numpy as np

import pickle

from pathlib import Path

from statannotations.Annotator import Annotator


import scipy.io as sio

# %%

bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"
# %%

clusters = [3, 4, 5, 6, 7]
gs = False
parcels = [100]
clusters = [3, 4, 5, 6, 7]
metric_names = ["euclidean", "cosine", "manhattan"]

# %%
for parcel in parcels:
    for metric_name in metric_names:
        for fit in [True, False]:
            for cluster in clusters:

                mat_dir = kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"
                mat_fname = (
                    mat_dir
                    / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
                )
                mat = sio.loadmat(mat_fname)

                rate_df = pd.DataFrame(
                    [
                        [row[0][0], row[1][0][0], row[2][0][0]]
                        for row in mat[f"cluster_{cluster}"][0][0][3]
                    ],
                    columns=["Subject", "Value", "Label"],
                )
                plot_params = {
                    "data": rate_df,
                    "x": "Label",
                    "y": "Value",
                    "order": np.arange(1, 7),
                }

                f, a = plt.subplots(figsize=(4, 4))
                sns.stripplot(**plot_params, ax=a, color="black", alpha=0.3)
                sns.boxplot(**plot_params, ax=a, whis=1.5, linewidth=2)
                a.set_yticks([])
                a.set_ylabel("Probability", size=14)
                a.set_xlabel("")
                a.spines["top"].set_visible(False)
                a.spines["right"].set_visible(False)
                a.tick_params(axis="both", which="major", labelsize=14)

                # Iterate through the boxplot components and set facecolor to None for the boxes
                for i, box in enumerate(
                    a.patches
                ):  # patches contain the boxes of the boxplot
                    col = (
                        box.get_edgecolor()
                    )  # Get the edge color (will use this for the line and edge)
                    box.set_facecolor(
                        "None"
                    )  # Set facecolor to 'None' to make it transparent
                    box.set_edgecolor(col)  # Ensure the edge color remains unchanged

                stats_df_fname = (
                    mat_dir
                    / f"rate_stats_metric_{metric_name}_cluster_{cluster}_parcel_{parcel}_gs_{gs}_fit_{fit}.csv"
                )
                stats_df = pd.read_csv(stats_df_fname)

                pairs = list(itertools.combinations(range(1, 7), 2))
                pvals = [
                    stats_df.loc[stats_df["contrast"] == f"pattern{a} - pattern{b}"][
                        "pvalue"
                    ].values[0]
                    for a, b in pairs
                ]

                annotator = Annotator(a, pairs, **plot_params)
                annotator.configure(
                    test=None,
                    loc="inside",
                    text_format="simple",
                    hide_non_significant=True,
                )
                annotator.set_pvalues(pvals)
                annotator.annotate()


# %%
