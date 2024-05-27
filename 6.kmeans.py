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
    default=True,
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
with open(kmeans_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "wb") as f:
    pickle.dump(kmeans, f)

# %%

with open(kmeans_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "rb") as f:
    model = pickle.load(f)

stability_order = np.array(
    [
        np.std(model.cluster_centers_[i, :])
        for i in range(model.cluster_centers_.shape[0])
    ]
)
order = stability_order.argsort()[::-1]
corrected_patterns = model.cluster_centers_[order, :]

labels = model.labels_
for i in range(len(labels)):
    labels[i] = np.where(order == labels[i])[0][0]

savedict = {"main_patterns": corrected_patterns, "pattern_labels": labels}

sio.savemat(
    kmeans_dir / f"corrected_patterns_parcel_{parcel}_cluster_{cluster}.mat", savedict
)
# %%
# %%
