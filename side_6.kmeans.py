# %%
from utils.ml_helper import get_pattern_dataset
from utils.denoise_helper import str2bool

from argparse import ArgumentParser
from pathlib import Path
import pickle

import pandas as pd
import numpy as np
import scipy.io as sio

# from sklearn.cluster import KMeans
# from sklearn.preprocessing import normalize

from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import (
    kmeans_plusplus_initializer,
    random_center_initializer,
)

from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from pyclustering.utils.metric import distance_metric, type_metric

state = 2024

# %%
parser = ArgumentParser(description="Run kmeans")

parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=str, help="Parcellation"
)

parser.add_argument(
    "--cluster", metavar="cluster", nargs=1, type=int, help="Number of clusters to use"
)

parser.add_argument(
    "--gs",
    type=str2bool,
    nargs="?",
    help="Whether to load data with gs regressed",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    nargs="?",
    help="Whether to load data with events fit",
)

args = parser.parse_args()
parcel = args.parcel
cluster = args.cluster
gs = args.gs
fit = args.fit


if isinstance(parcel, list):
    parcel = parcel[0]

if isinstance(cluster, list):
    cluster = cluster[0]

if isinstance(gs, list):
    gs = gs[0]

if isinstance(fit, list):
    fit = fit[0]
# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"

kmeans_dir.mkdir(parents=True, exist_ok=True)

# %%
df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)
data = df.filter(like="conn").values


# %%
def cosine_distance(A, B):
    cosine_similarity = np.dot(A, B) / ((np.linalg.norm(A) * np.linalg.norm(B)))
    return 1 - cosine_similarity


def euclidean_distance(A, B):
    return np.linalg.norm(A - B) ** 2


# %%
# euclidean distance
metric = distance_metric(type_metric.USER_DEFINED, func=euclidean_distance)

initial_centers = kmeans_plusplus_initializer(
    data, amount_centers=cluster, metric=metric
).initialize()

kmeans_instance = kmeans(data, initial_centers, metric=metric)
kmeans_instance.process()
clusters = kmeans_instance.get_clusters()
final_centers = kmeans_instance.get_centers()

# %%
# cosine similarity
metric = distance_metric(type_metric.USER_DEFINED, func=cosine_distance)

initial_centers = kmeans_plusplus_initializer(
    data, amount_centers=cluster, metric=metric
).initialize()

kmeans_instance = kmeans(data, initial_centers, metric=metric)
kmeans_instance.process()
clusters = kmeans_instance.get_clusters()
final_centers = kmeans_instance.get_centers()
