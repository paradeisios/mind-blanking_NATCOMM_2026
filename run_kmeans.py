# %%
import random
from argparse import ArgumentParser
from pathlib import Path

import h5py

from utils.distance_metrics import *
from utils.kmeans_helper import *
from utils.io import make_pattern_dataset
from utils.parallel_helper import str2bool

# %%
state = 2024

# %%
parser = ArgumentParser(description="Run kmeans clusteric")

parser.add_argument(
    "--metric", nargs=1, type=str, help="Which clustering metric to use"
)

parser.add_argument("--parcel", nargs=1, type=int, help="Which parcellation to use.")

parser.add_argument(
    "--cluster",
    type=str,
    nargs=1,
    help="How many clusters to run",
)


parser.add_argument(
    "--gs",
    type=str2bool,
    nargs=1,
    help="Whether to use data with global signal regressed out",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    nargs=1,
    help="Whether to use data with experimental events regressed out",
)

args = parser.parse_args()
metric = args.metric[0] if isinstance(args.metric, list) else args.metric
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
cluster = args.cluster[0] if isinstance(args.cluster, list) else args.cluster
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"

kmeans_dir.mkdir(parents=True, exist_ok=True)

# %%
pattern_fname = (
    pattern_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"patterns_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"
)
# %%
if not pattern_fname.exists():
    make_pattern_dataset(pattern_dir, parcel, gs, fit)

# %%
data_dict = {
    "alert_pointer": [],
    "mental_pointer": [],
    "patterns": [],
    "run_pointer": [],
    "subj_pointer": [],
}

with h5py.File(pattern_fname, "r") as h5f:
    for key in data_dict.keys():
        data_dict[key].append(h5f[key][()])


# %%
metric = get_kmeans_metric(metric_name=metric, optimal=True)

# %%
initial_centers = kmeans_plusplus_initializer(
    data_dict["patterns"][0], cluster, metric=metric, random_state=state
).initialize()

kmeans_instance = kmeans(
    data_dict["patterns"][0], initial_centers, metric=metric, itermax=200
)

kmeans_instance.process()
centroids = kmeans_instance.get_clusters()
centers = kmeans_instance.get_centers()

# %%
