# %%
from utils.io import get_pattern_dataset
from utils.distance_metrics import *
from utils.kmeans_helper import *
from utils.parallel_helper import str2bool
from utils.plotter.pattern_plotter import plot_patterns

from argparse import ArgumentParser
from pathlib import Path

import scipy.io as sio

import random

random.seed(2024)

# %%
# parser = ArgumentParser(description="Run kmeans")

# parser.add_argument(
#     "--parcel", metavar="parcel", nargs=1, type=str, help="Parcellation"
# )

# parser.add_argument(
#     "--cluster", metavar="cluster", nargs=1, type=int, help="Number of clusters to use"
# )

# parser.add_argument(
#     "--gs",
#     type=str2bool,
#     nargs="?",
#     help="Whether to load data with gs regressed",
# )

# parser.add_argument(
#     "--fit",
#     type=str2bool,
#     nargs="?",
#     help="Whether to load data with events fit",
# )

# args = parser.parse_args()
# parcel = args.parcel
# cluster = args.cluster
# gs = args.gs
# fit = args.fit


# if isinstance(parcel, list):
#     parcel = parcel[0]

# if isinstance(cluster, list):
#     cluster = cluster[0]

# if isinstance(gs, list):
#     gs = gs[0]

# if isinstance(fit, list):
#     fit = fit[0]

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"


kmeans_dir.mkdir(parents=True, exist_ok=True)

gs = False
parcel = 100
clusters = [3, 4, 5, 6, 7]
metric_names = ["euclidean", "cosine", "manhattan"]

# %%
for metric_name in metric_names:
    for fit in [False]:

        df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)
        df = df.reset_index()
        data = df.filter(like="conn").values

        res = {}

        out_dir = kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"

        for cluster in clusters:

            print(f"Working on cluster {cluster} ...")

            metric = get_kmeans_metric(metric_name=metric_name)

            centroids, centers, labels = fit_kmeans(data, cluster, metric=metric)

            rate_df = get_participant_rates(df, labels)

            new_centers, new_labels = reorder_patterns_by_metastability(centers, labels)

            new_rate_df = get_participant_rates(df, new_labels)

            new_rate_df.to_csv(
                out_dir
                / f"kmeans_metric_{metric_name}_cluster_{cluster}_parcel_{parcel}_gs_{gs}_fit_{fit}.csv"
            )

            res[f"cluster_{cluster}"] = {}
            res[f"cluster_{cluster}"]["labels"] = labels
            res[f"cluster_{cluster}"]["new_labels"] = new_labels
            res[f"cluster_{cluster}"]["rate_df"] = rate_df
            res[f"cluster_{cluster}"]["new_rate_df"] = new_rate_df
            res[f"cluster_{cluster}"]["centers"] = centers
            res[f"cluster_{cluster}"]["new_centers"] = new_centers

        res["data"] = data
        res["fit"] = fit
        res["gs"] = gs
        res["parcel"] = parcel
        res["metric_name"] = metric_name

        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = (
            out_dir
            / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
        )
        sio.savemat(file_name=out_name, mdict=res)
# %%
for metric_name in metric_names:
    for fit in [False]:
        mat_dir = kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"
        mat_fname = (
            mat_dir
            / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
        )
        mat = sio.loadmat(mat_fname)
        title = f"Metric name : {metric_name}"
        plot_patterns(mat, title=title)
#%%

# # %%
# # Examine solo clustering of sessions
# for metric_name in metric_names:

#     for fit in [True, False]:

#         df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)

#         for run in df["run"].unique():

#             tmp_df = df.query("run==@run").reset_index()
#             data = tmp_df.filter(like="conn")

#             res = {}

#             for cluster in clusters:

#                 print(metric_name, fit, run, cluster)

#                 metric = get_kmeans_metric(metric_name=metric_name)

#                 centroids, centers, labels = fit_kmeans(data, cluster, metric=metric)

#                 rate_df = get_participant_rates(tmp_df, labels)

#                 new_centers, new_labels = reorder_patterns_by_metastability(
#                     centers, labels
#                 )

#                 new_rate_df = get_participant_rates(tmp_df, new_labels)

#                 res[f"cluster_{cluster}"] = {}
#                 res[f"cluster_{cluster}"]["labels"] = labels
#                 res[f"cluster_{cluster}"]["new_labels"] = new_labels
#                 res[f"cluster_{cluster}"]["rate_df"] = rate_df
#                 res[f"cluster_{cluster}"]["new_rate_df"] = new_rate_df
#                 res[f"cluster_{cluster}"]["centers"] = centers
#                 res[f"cluster_{cluster}"]["new_centers"] = new_centers

#             res["data"] = data
#             res["fit"] = fit
#             res["gs"] = gs
#             res["parcel"] = parcel
#             res["metric_name"] = metric_name


#             out_dir.mkdir(parents=True, exist_ok=True)
#             out_name = (
#                 out_dir
#                 / f"kmeans_metric_run_{run}_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
#             )
#             sio.savemat(file_name=out_name, mdict=res)

# # %%
# # Examine solo clustering of sessions
# for metric_name in ["euclidean"]:

#     for fit in [False]:

#         df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)


#         out_dir = kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_{fit}"

#         out_dir.mkdir(parents=True, exist_ok=True)
#         out_name = (
#             out_dir
#             / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
#         )

#         mat = sio.loadmat(out_name)
#         title = f"Run {run}, Metric {metric_name}, Fit {fit}, Parcel {parcel}"
#         plot_patterns(mat, title=title)

# %%
