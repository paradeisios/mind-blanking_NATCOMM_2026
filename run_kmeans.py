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

from lib.constants import CONN_DIR, KMEANS_DIR, SEED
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
# %% DEV OPTIONS

metric = "euclidean"
k_clusters = 4
task = "gonogo"
parcel = 100
remove_gs = False
remove_task = False

# %% load data

if task == "gonogo":
    con_fname_list = 
# %% load metric ?

# %% initialize cluster
# %% run kmeans

# %% extract centroids and centers
# %% get labels from centroids


# %% create output dictionary


# %% save results
