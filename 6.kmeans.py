# %%
from utils.ml import *

from argparse import ArgumentParser
from pathlib import Path
import pickle

import pandas as pd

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

args = parser.parse_args()
parcel = args.parcel
cluster = args.cluster


if isinstance(parcel, list):
    parcel = parcel[0]

if isinstance(cluster, list):
    cluster = cluster[0]

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"

kmeans_dir.mkdir(parents=True, exist_ok=True)
# %%
df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir)
data = df.filter(like="conn").values

# %%
kmeans = KMeans(n_clusters=cluster, n_init=500, max_iter=200, random_state=state).fit(
    data
)
with open(kmeans_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "wb") as f:
    pickle.dump(kmeans, f)

# %%
print(f"Finished kmeans on parcel {parcel}, cluster {cluster}")

# %%
