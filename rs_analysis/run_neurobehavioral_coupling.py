# %%
import sys

sys.path.append("/home/boulakispar/Documents/GitLab/mb_monash/")

import time
from datetime import datetime
from pathlib import Path
from argparse import ArgumentParser

import scipy.io as sio
import pandas as pd

from utils.parallel_helper import str2bool
from utils.distance_metrics import get_kmeans_metric
from utils.io import load_mat_patterns

# %%
start = time.time()

# %%
parser = ArgumentParser(description="Run neurobehavioral coupling")

parser.add_argument(
    "--metric", nargs=1, type=str, help="Which clustering metric to use"
)

parser.add_argument(
    "--cluster",
    type=int,
    nargs=1,
    help="How many clusters to run",
)

parser.add_argument("--parcel", nargs=1, type=int, help="Which parcellation to use.")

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
rs_bids_dir = bids_dir / "rest"
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = rs_bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"
distances_dir = (
    rs_bids_dir / "derivatives" / "analysis" / "with_subcortical" / "distances"
)

# %%
metric_func = get_kmeans_metric(metric, return_function=True)
data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit)

# %%
dfc_patterns = data_dict["patterns"]

# %%
kmeans_file = (
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_False"
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-False.mat"
)
mat = sio.loadmat(kmeans_file, simplify_cells=True)
centers = mat["sorted_centers"]
# %%
dfs = []

for ii, patt in enumerate(dfc_patterns):

    distances = []
    center_names = []
    for jj, center in enumerate(centers):

        distances.append(metric_func(patt, center))
        center_names.append(f"P{jj+1}")

    distance_from_center_df = pd.DataFrame([distances], columns=center_names)
    distance_from_center_df = distance_from_center_df.assign(
        subj_ID=data_dict["subj_pointer"][ii]
    )
    distance_from_center_df = distance_from_center_df.assign(
        run_ID=data_dict["run_pointer"][ii]
    )
    distance_from_center_df = distance_from_center_df.assign(
        alert=data_dict["alert_pointer"][ii]
    )
    distance_from_center_df = distance_from_center_df.assign(
        mental=data_dict["mental_pointer"][ii]
    )

    dfs.append(distance_from_center_df)

# %%
res = pd.concat(dfs)
# %%
out_dir = distances_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
out_dir.mkdir(exist_ok=True, parents=True)

out_name = (
    out_dir
    / f"distances_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.tsv.gz"
)
res.to_csv(out_name, sep="\t", compression="gzip")
# %%
end = time.time()

iso_format_time = datetime.now().isoformat()
print(
    f"{iso_format_time} --- Finished Metric {metric}, Cluster {cluster}, Parcel {parcel}, GS {gs}, Fit {fit} --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
