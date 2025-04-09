#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-04-09
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import time
from argparse import ArgumentParser

import scipy.io as sio
from mne.utils import set_log_file

from lib.logger import *
from lib.parallel import *
from lib.kmeans import *
from lib.constants import *

# %%
start = time.time()

# %%
parser = ArgumentParser(description="Run distance estimation")

parser.add_argument(
    "--metric",
    nargs=1,
    type=str,
    help="Which clustering metric to use",
    choices=["euclidean", "manhattan", "cosine"],
)
parser.add_argument(
    "--k-clusters",
    nargs=1,
    type=int,
    help="How many clusters to use for clustering",
    choices=[3, 4, 5, 6, 7, 8],
)
parser.add_argument(
    "--distance-from",
    nargs=1,
    type=str,
    help="Whether to estimate distance from the go/nogo or the rest clusters",
    choices=["gonogo", "rest"],
)

parser.add_argument(
    "--parcel",
    nargs=1,
    type=int,
    choices=[100, 200, 400, 600, 1000],
    help="Parcellation size to use",
)
parser.add_argument(
    "--remove-gs",
    nargs=1,
    type=str2bool,
    help="Regress global signal (GS + 3 expansion)",
)
parser.add_argument(
    "--remove-task",
    nargs=1,
    type=str2bool,
    help="Create a task regressor for SART task and include it in GLM",
)

args = parser.parse_args()

metric = args.metric[0] if isinstance(args.metric, list) else args.metric
k_clusters = (
    args.k_clusters[0] if isinstance(args.k_clusters, list) else args.k_clusters
)
distance_from = (
    args.distance_from[0] if isinstance(args.distance_from, list) else args.task
)
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
remove_gs = args.remove_gs[0] if isinstance(args.remove_gs, list) else args.remove_gs
remove_task = (
    args.remove_task[0] if isinstance(args.remove_task, list) else args.remove_task
)

# %%
n_roi = parcel + 32

distance_template = f"distances_from-{distance_from}_metric-{metric}_k-clusters-{k_clusters}_regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}"

match metric:
    case "manhattan":
        distance_func = manhattan_distance
    case "euclidean":
        distance_func = squared_euclidean_distance
    case "cosine":
        distance_func = cosine_distance
# %%
DISTANCES_DIR.mkdir(parents=True, exist_ok=True)

log_out_name = KMEANS_DIR / f"{distance_template}.log"
set_log_file(log_out_name, overwrite=False)
configure_logging()
log_versions()

# %%
logger.info("Starting KMeans clustering ...")
logger.info(f"Clustering function: {metric, distance_func}")
logger.info(f"K Clusters: {k_clusters}")
logger.info(f"Distance from clusters: {distance_from}")
logger.info(f"N Parcels: {n_roi}")
logger.info(f"Remove global signal: {remove_gs}")
logger.info(f"Remove task events: {remove_task}")


# %%
if distance_from == "gonogo":
    kmeans_fname = (
        KMEANS_DIR
        / f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{distance_from}_regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}.mat"
    )
else:
    kmeans_fname = (
        KMEANS_DIR
        / f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{distance_from}_regressGS-{remove_gs}_nROI-{n_roi}.mat"
    )

logger.info(f"Loading KMeans clusters from {kmeans_fname}")
mat = sio.loadmat(kmeans_fname, simplify_cells=True)

# %%
con_fname_list = list(
    CONN_DIR.rglob(
        f"*/sub-*_task-gonogo_run-0*_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_IPC.mat"
    )
)
logger.info(f"Found {len(con_fname_list)} .mat files ...")
logger.info(f"Loading .mat files. Make a coffee, takes a while ...")

data_dict = load_mat_files(con_fname_list)
logger.info("Loaded .mat files")

# %%
logger.info("Starting distance extraction. Go take a second coffee ...")

dfs = []

for ii, conn_mat in enumerate(data_dict["conn"]):

    distances = [distance_func(center, conn_mat) for center in mat["centers"]]
    center_names = [f"P{jj+1}" for jj in range(len(mat["centers"]))]

    distance_from_center_df = pd.DataFrame([distances], columns=center_names)

    distance_from_center_df = distance_from_center_df.assign(
        subj_id=data_dict["subj_id"][ii]
    )
    distance_from_center_df = distance_from_center_df.assign(
        run_id=data_dict["run_id"][ii]
    )

    dfs.append(distance_from_center_df)

res = pd.concat(dfs).reset_index()

# %%
events_dfs = []
for (subject, run), data in res.groupby(["subj_id", "run_id"], sort=False):

    subject_dfs = []
    for lag in range(0, 4):

        lag_fname = list(
            BEHAV_DIR.rglob(
                f"{subject}_task-gonogo_run-0{run}_desc-lag-{lag}_events.tsv"
            )
        )[0]
        lag_df = pd.read_csv(lag_fname, sep="\t")

        assert data.shape[0] == lag_df.shape[0]

        event_df = lag_df[["mental", "alert"]]
        event_df.columns = [col + f"_lag_{lag}" for col in event_df.columns]
        subject_dfs.append(event_df)

    subject_df = pd.concat(subject_dfs, axis=1)
    assert data.shape[0] == subject_df.shape[0]

    events_dfs.append(subject_df)

event_df = pd.concat(events_dfs).reset_index()
# %%
res = pd.concat([res, event_df], axis=1)
# %%
out_name = DISTANCES_DIR / f"{distance_template}_dataframe.tsv.gz"
res.to_csv(out_name, sep="\t", compression="gzip")

# %%
# %%
end = time.time()
logger.info(
    f" Finished distances pipeline --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
remove_file_logging()
