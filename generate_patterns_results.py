# %%
from pathlib import Path

import pandas as pd
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

from utils.distance_metrics import *
from utils.kmeans_helper import *
from utils.plotter.pattern_plotter import *
from utils.lists.list_parcel import parcels
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.lists.list_metrics import metrics
from utils.lists.list_clusters import clusters

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018" / "with_subcortical"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"

# %%
metric = "manhattan"
parcel = 100
fit = "False"
gs = "False"
cluster = 3

# %%
f = plt.figure(figsize=(14, 14))
grid = GridSpec(len(clusters) + 2, max(clusters) + 1, figure=f)

# %%
for ii, cluster in enumerate(clusters):

    kmeans_file = (
        kmeans_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
    )

    mat = sio.loadmat(kmeans_file, simplify_cells=True)

    for jj in range(cluster):

        tmp_ax = f.add_subplot(grid[ii, jj])

        patterns = mat["sorted_centers"][jj]
        patterns_matrix = vector_to_matrix(patterns, parcel, add_subcortical=True)


# %%
def load_order_file(atlas_dir, parcel, add_subcortical=True):

    atlas_fname = (
        atlas_dir
        / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
    )

    atlas_df = pd.read_csv(atlas_fname, sep="\t")

    if add_subcortical:
        subcort_atlas_fname = atlas_dir / "lut_cortsubcort.txt"
        column_names = ["index", "name", "a", "b", "c", "d"]

        subcort_df = pd.read_csv(
            subcort_atlas_fname, sep="\s+", header=None, names=column_names
        )
        subcort_df["index"] = subcort_df["index"] + parcel

        atlas_df = pd.concat(
            [atlas_df[["name", "index"]], subcort_df[["name", "index"]]]
        )

    return atlas_df
