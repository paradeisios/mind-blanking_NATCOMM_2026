#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-23
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import time
from argparse import ArgumentParser

import scipy.io as sio
from mne.utils import set_log_file
from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer

from lib.constants import CONN_DIR, KMEANS_DIR, SEED, SCHAEFER_EXT_DIR, NETWORK_ORDER
from lib.kmeans import *
from lib.distances import *
from lib.logger import *
from lib.parallel import *

# %% KMeans start time
start = time.time()

# %% Create a parser
parser = ArgumentParser(description="Run KMeans clustering")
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
    "--task",
    nargs=1,
    type=str,
    help="Whether to cluster go/nogo or rest runs",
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
task = args.task[0] if isinstance(args.task, list) else args.task
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
remove_gs = args.remove_gs[0] if isinstance(args.remove_gs, list) else args.remove_gs
remove_task = (
    args.remove_task[0] if isinstance(args.remove_task, list) else args.remove_task
)
# %% Validate argument combinations
if task == "rest" and remove_task:
    parser.error("The option '--remove-task' cannot be 'True' when '--run' is 'rest'.")


# %%
n_roi = parcel + 32

# %%
if task == "gonogo":
    kmeans_template = f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{task}_regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}"
else:
    kmeans_template = f"kmeans_metric-{metric}_k-clusters-{k_clusters}_task-{task}_regressGS-{remove_gs}_nROI-{n_roi}"

# %%
KMEANS_DIR.mkdir(parents=True, exist_ok=True)

log_out_name = KMEANS_DIR / f"{kmeans_template}.log"
set_log_file(log_out_name, overwrite=False)
configure_logging()
log_versions()

# %%
logger.info("Starting KMeans clustering ...")
logger.info(f"Clustering function: {metric}")
logger.info(f"K Clusters: {k_clusters}")
logger.info(f"Data to cluster: {task}")
logger.info(f"N Parcels {n_roi}")
logger.info(f"Remove global signal {remove_gs}")
logger.info(f"Remove task events {remove_task}")

# %% load data
if task == "gonogo":
    con_fname_list = list(
        CONN_DIR.rglob(
            f"*/sub-*_task-{task}_run-0*_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_IPC.mat"
        )
    )
elif task == "rest":
    con_fname_list = list(
        CONN_DIR.rglob(
            f"*/sub-*_task-{task.capitalize()}_desc-regressGS-{remove_gs}_nROI-{n_roi}_IPC.mat"
        )
    )
else:
    logger.error("You did not input 'rest' or 'gonogo'")

logger.info(f"Found {len(con_fname_list)} .mat files ...")
logger.info(f"Loading .mat files. Make a coffee, takes a while ...")

data_dict = load_mat_files(con_fname_list)
logger.info(f"Loaded .mat files")

# %% load metric ?
logger.info(f"Loading distance metric: {metric}")
distance_metric, distance_function = get_kmeans_metric(metric)

# %% initialize cluster
logger.info(f"Initilizing clusters ...")

initial_centers = kmeans_plusplus_initializer(
    data=data_dict["conn"],
    amount_centers=k_clusters,
    random_state=SEED,
    metric=distance_metric,
).initialize()

# %% run kmeans
logger.info(f"Fitting KMeans ...")

kmeans_instance = kmeans(
    data=data_dict["conn"],
    initial_centers=initial_centers,
    metric=distance_metric,
    itermax=200,
    ccore=True,
)

kmeans_instance.process()

logger.info("Successfully fitted KMeans!")

# %%
logger.info("Extracting KMeans info ...")

# extract centroids and centers
centroids = kmeans_instance.get_clusters()
centers = kmeans_instance.get_centers()

labels = np.zeros(data_dict["conn"].shape[0])
for ii in range(k_clusters):
    labels[centroids[ii]] = ii

# %% #reordering patterns and rois to make them standardized and clean
sorted_centers, sorted_labels = reorder_patterns_by_metastability(centers, labels)

# %% reordering roi to make the plots look cleaner
logger.info(f"Loading network descriptive file from {SCHAEFER_EXT_DIR}")

roi_df = load_network_order_file(
    atlas_dir=SCHAEFER_EXT_DIR, parcel=parcel, network_order=NETWORK_ORDER
)

# first create a new ordering based on what i want in network order
new_order = {}
for network in NETWORK_ORDER:
    net_indx = roi_df.query("belongs == @network").index.values
    new_order[network] = net_indx

new_order_indx = np.concatenate(list(new_order.values()))

# loop over patterns and rearanged each
new_patterns = []
for pattern in sorted_centers:
    mat_pattern = vector_to_matrix(pattern, parcel=parcel)
    aranged_mat_pattern = mat_pattern[new_order_indx, :][:, new_order_indx]
    aranged_vector_pattern = matrix_to_vector(aranged_mat_pattern, parcel=parcel)
    new_patterns.append(aranged_vector_pattern)

sorted_aranged_centers = np.array(new_patterns)

# %% save results
logger.info("Saving KMeans results ...")

res = {
    "params": {
        "k_clusters": k_clusters,
        "parcel": parcel,
        "metric": metric,
        "task": task,
        "remove_task": remove_task,
        "remove_gs": remove_gs,
    },
    "labels": sorted_labels,
    "centers": sorted_aranged_centers,
    "net_order": new_order,
}

out_name = KMEANS_DIR / f"{kmeans_template}.mat"
sio.savemat(file_name=out_name, mdict=res)

logger.info(f"Saving KMeans at {out_name}")
# %%
end = time.time()
logger.info(
    f" Finished KMeans pipeline --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
remove_file_logging()
