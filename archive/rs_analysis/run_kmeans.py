# %%
import sys

sys.path.append("/home/boulakispar/Documents/GitLab/mb_monash/")

from argparse import ArgumentParser
from pathlib import Path
from datetime import datetime
import time

import scipy.io as sio
from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import (
    random_center_initializer,
    kmeans_plusplus_initializer,
)


from utils.kmeans_helper import (
    get_labels_from_pycluster,
    get_kmeans_metric,
    reorder_patterns_by_metastability,
)
from utils.io import load_mat_patterns
from utils.parallel_helper import str2bool

# %%
start = time.time()
state = 2024
# %%
parser = ArgumentParser(description="Run kmeans clusteric")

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

args = parser.parse_args()
metric = args.metric[0] if isinstance(args.metric, list) else args.metric
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
cluster = args.cluster[0] if isinstance(args.cluster, list) else args.cluster
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit

# %%
bids_dir = Path("/data/project/mb_monash/bids/rest")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"

kmeans_dir.mkdir(parents=True, exist_ok=True)

# %%
# if you only have subjective files, merge them, then delete the individual ones
data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit, rest=True)
# %%
# load metric
metric_func = get_kmeans_metric(metric_name=metric, return_function=False)
# %%

initial_centers = kmeans_plusplus_initializer(
    data=data_dict["patterns"],
    amount_centers=cluster,
    random_state=state,
    metric=metric_func,
).initialize()


kmeans_instance = kmeans(
    data=data_dict["patterns"],
    initial_centers=initial_centers,
    metric=metric_func,
    itermax=200,
)
# fit kmeans
kmeans_instance.process()

# extract centroids and centers
centroids = kmeans_instance.get_clusters()
centers = kmeans_instance.get_centers()

# get labels from centroids
labels = get_labels_from_pycluster(data_dict, centroids)
sorted_centers, sorted_labels = reorder_patterns_by_metastability(centers, labels)

# %%
res = {}
res["params"] = {}
res["params"]["cluster"] = cluster
res["params"]["parcel"] = parcel
res["params"]["metric"] = metric
res["params"]["fit"] = fit
res["params"]["gs"] = gs
res["centroids"] = centers
res["labels"] = labels
res["sorted_centers"] = sorted_centers
res["sorted_labels"] = sorted_labels

# %%
out_dir = kmeans_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
out_dir.mkdir(parents=True, exist_ok=True)

out_name = (
    out_dir
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
)

sio.savemat(file_name=out_name, mdict=res)
end = time.time()
# %%
iso_format_time = datetime.now().isoformat()
print(
    f"{iso_format_time} --- Finished Metric {metric}, Cluster {cluster}, Parcel {parcel}, GS {gs}, Fit {fit} --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
