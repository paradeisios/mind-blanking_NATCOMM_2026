# %%
import pickle
import time
from argparse import ArgumentParser
from pathlib import Path
from datetime import datetime

import pandas as pd
from julearn import run_cross_validation
from julearn.utils import configure_logging
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
    RepeatedStratifiedKFold,
)

from utils.io import prepare_classification_dataset
from utils.parallel_helper import str2bool
from utils.ml_helper import RepeatedStratifiedGroupKFold
from utils.ml_helper import get_creator
from utils.ml_helper import STATE, N_SPLITS, N_REPEATS, METRICS

# %%
start = time.time()
# %%
parser = ArgumentParser(description="Run classification ")

parser.add_argument(
    "--parcel",
    metavar="PARCELLATION SIZE",
    nargs=1,
    type=int,
    help="Parcellation",
    choices=[100, 400],
)

parser.add_argument(
    "--lag",
    type=int,
    nargs=1,
    metavar="BOLD TR LAG",
    help="Which lag to use",
    choices=[0, 1, 2],
)

parser.add_argument(
    "--gs",
    type=str2bool,
    metavar="GLOBAL SIGNAL",
    nargs=1,
    help="Whether to load data with gs regressed",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    metavar="FIT EVENTS",
    nargs=1,
    help="Whether to load data with events fit",
)

parser.add_argument(
    "--model",
    type=str,
    metavar="CLASSIFICATION MODEL",
    nargs=1,
    help="Which model to use",
)

parser.add_argument(
    "--sample",
    type=str,
    metavar="SAMPLING SCHEME",
    nargs=1,
    help="Whether to classify in or out of sample",
    choices=["in", "out"],
)

parser.add_argument(
    "--item",
    type=str,
    nargs=1,
    metavar="REPORTED STATE",
    help="Whether to classify mental or alert states",
    choices=["mental", "alert"],
)

args = parser.parse_args()
parcel = args.parcel[0] if isinstance(args.parcel[0], list) else args.parcel
gs = args.gs[0] if isinstance(args.gs[0], list) else args.gs
fit = args.fit[0] if isinstance(args.fit[0], list) else args.fit
lag = args.lag[0] if isinstance(args.lag[0], list) else args.lag
model = args.model[0] if isinstance(args.model[0], list) else args.model
sample = args.sample[0] if isinstance(args.sample[0], list) else args.sample

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
classification_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "classification"
)

# %%
parcel = 100
fit = False
gs = False
item = "mental"
sample = "out"
model = "brf"
lag = 0


# %%
df, pos_label = prepare_classification_dataset(
    pattern_dir=pattern_dir, parcel=parcel, gs=gs, fit=fit, item=item, lag=lag
)

# %%
if sample == "in":

    inner_cv = StratifiedKFold(n_splits=N_SPLITS, random_state=STATE, shuffle=True)
    outer_cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=STATE
    )
elif sample == "out":
    inner_cv = StratifiedGroupKFold(n_splits=N_SPLITS, random_state=STATE, shuffle=True)
    outer_cv = RepeatedStratifiedGroupKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=STATE
    )
else:
    raise ValueError(f"Expected 'in' or 'out', got {sample}")

search_params = {
    "kind": "bayes",
    "cv": inner_cv,
    "scoring": "f1",
    "n_iter": 10,
}

# %%
X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%
configure_logging(level="DEBUG")
creator = get_creator(model)

# %%
if sample == "in":

    scores, estimator, inspector = run_cross_validation(
        X=X,
        y="labels",
        X_types=X_types,
        scoring=METRICS,
        pos_labels=pos_label,
        cv=outer_cv,
        data=df,
        model=creator,
        search_params=search_params,
        return_estimator="all",
        return_inspector=True,
        return_train_score=True,
        n_jobs=-1,
        seed=STATE,
    )

elif sample == "out":

    scores, estimator, inspector = run_cross_validation(
        X=X,
        y="labels",
        X_types=X_types,
        scoring=METRICS,
        pos_labels=pos_label,
        cv=outer_cv,
        data=df,
        model=creator,
        search_params=search_params,
        return_estimator="all",
        return_inspector=True,
        return_train_score=True,
        n_jobs=-1,
        seed=STATE,
        groups="id",
    )

else:
    raise ValueError(f"Expected 'in' or 'out', got {item}")

# %%
scores["model"] = model

scores_out_dir = (
    classification_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"sample_{sample}"
    / "scores"
)
scores_out_dir.mkdir(parents=True, exist_ok=True)

scores.to_csv(
    scores_out_dir
    / f"item-{item}_sample-{sample}_model-{model}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_scores.csv"
)

# %%

estimator_out_dir = (
    classification_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"sample_{sample}"
    / "estimators"
)

estimator_out_dir.mkdir(parents=True, exist_ok=True)

with open(
    estimator_out_dir
    / f"item-{item}_sample-{sample}_model-{model}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)


# %%

inspector_out_dir = (
    classification_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"sample_{sample}"
    / "inspectors"
)

inspector_out_dir.mkdir(parents=True, exist_ok=True)

with open(
    inspector_out_dir
    / f"item-{item}_sample-{sample}_model-{model}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_inspector.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

# %%
end = time.time()
# %%
iso_format_time = datetime.now().isoformat()
print(
    f"{iso_format_time} --- Finished State {item}, Sample {sample}, Model {model}, Parcel {parcel}, GS {gs}, Fit {fit}, Lag  {lag} --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
