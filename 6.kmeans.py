# %%
from utils.ml import *

from argparse import ArgumentParser
from pathlib import Path
import pickle

import pandas as pd
import numpy as np
import scipy.io as sio

from sklearn.cluster import KMeans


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
    metavar="gs",
    nargs=1,
    type=bool,
    help="Select roi with gs regressed.",
    default=False,
)

parser.add_argument(
    "--fit",
    metavar="fit",
    nargs=1,
    type=bool,
    help="Select roi with events fit.",
    default=False,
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
kmeans = KMeans(n_clusters=cluster, n_init=500, max_iter=200, random_state=state).fit(
    data
)
(kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}").mkdir(
    parents=True, exist_ok=True
)
with open(
    kmeans_dir
    / f"kmeans_model_parcel_{parcel}_k_{cluster}_gs_{gs}_fit_events_{fit}.pkl",
    "wb",
) as f:
    pickle.dump(kmeans, f)

print(fit, gs)
# %%
