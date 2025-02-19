# %%
from pathlib import Path
from argparse import ArgumentParser

import h5py
import scipy.io as sio

from utils.io import extend_events
from utils.parallel_helper import str2bool

# %%
parser = ArgumentParser(description="Run brain-body coupling")

parser.add_argument(
    "--metric", nargs=1, type=str, help="Which clustering metric to use"
)

parser.add_argument("--parcel", nargs=1, type=int, help="Which parcellation to use.")

parser.add_argument(
    "--cluster",
    type=int,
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

parser.add_argument(
    "--lag",
    type=int,
    nargs=1,
    help="Which lag to use",
)

args = parser.parse_args()
metric = args.metric[0] if isinstance(args.metric, list) else args.metric
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
cluster = args.cluster[0] if isinstance(args.cluster, list) else args.cluster
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit
lag = args.lag[0] if isinstance(args.lag, list) else args.lag

# %%
metric = "manhattan"
lag = 0
parcel = 100
fit = False
gs = False
cluster = 4

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"
distances_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "distances"

distances_dir.mkdir(parents=True, exist_ok=True)

# %%
kmeans_fname = (
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.h5"
)

assert kmeans_fname.exists()
# %%
data_dict = {}

with h5py.File(kmeans_fname, "r") as h5f:
    for key in h5f.keys():
        data_dict[key] = []
        data_dict[key].append(h5f[key][()])
# %%
