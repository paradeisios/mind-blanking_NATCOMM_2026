# %%
from utils.ml_helper import *
from utils.parallel_helper import *
from utils.io import get_pattern_dataset

from julearn import run_cross_validation
from julearn.utils import configure_logging

from sklearn.model_selection import StratifiedGroupKFold

from pathlib import Path
import pandas as pd

import numpy as np
import scipy.io as sio

import pickle

from argparse import ArgumentParser

# %%
state = 2024

# %%
parser = ArgumentParser(
    description="Run classification of alert state in unknown participants"
)

parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=str, help="Parcellation"
)

parser.add_argument(
    "--lag",
    type=int,
    nargs="?",
    help="Which lag to use",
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

parser.add_argument(
    "--model",
    type=str,
    nargs="?",
    help="Which model to use",
)

args = parser.parse_args()
parcel = args.parcel
gs = args.gs
fit = args.fit
lag = args.lag
model = args.model


if isinstance(parcel, list):
    parcel = parcel[0]

if isinstance(gs, list):
    gs = gs[0]

if isinstance(fit, list):
    fit = fit[0]

if isinstance(lag, list):
    lag = lag[0]

if isinstance(model, list):
    model = model[0]


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

(classification_dir / f"parcel_{parcel}" / "out" / "dataframes").mkdir(
    parents=True, exist_ok=True
)
(classification_dir / f"parcel_{parcel}" / "out" / "models").mkdir(
    parents=True, exist_ok=True
)
(classification_dir / f"parcel_{parcel}" / "out" / "inspectors").mkdir(
    parents=True, exist_ok=True
)

# %%
df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)
data = df.loc[df[f"alert_lag{lag}"] != "-1"]
data["labels"] = data[f"alert_lag{lag}"].str.split("_", expand=True)[0]
data = data.replace({"labels": {"ExAlert": "Alert", "ExSleepy": "Sleepy"}})
data["id"] = pd.factorize(data["sub"])[0]

# %%
n_splits = 5
n_repeats = 10

inner_cv = StratifiedGroupKFold(n_splits=n_splits, random_state=state, shuffle=True)
outer_cv = RepeatedStratifiedGroupKFold(
    n_splits=n_splits, n_repeats=n_repeats, random_state=state
)

search_params = {
    "kind": "bayes",
    "cv": inner_cv,
    "scoring": "f1",
    "n_iter": 10,
}
scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%
configure_logging(level="DEBUG")
creator = get_creator(model)

# %%
scores, estimator, inspector = run_cross_validation(
    X=X,
    y="labels",
    X_types=X_types,
    scoring=scoring_metrics,
    pos_labels=["Sleepy"],
    cv=outer_cv,
    data=data,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=20,
    seed=state,
    groups="id",
)

scores["model"] = model

scores.to_csv(
    classification_dir
    / f"parcel_{parcel}"
    / "out"
    / "dataframes"
    / f"{model}_out_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
)

with open(
    classification_dir
    / f"parcel_{parcel}"
    / "out"
    / "models"
    / f"{model}_out_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    classification_dir
    / f"parcel_{parcel}"
    / "out"
    / "inspectors"
    / f"{model}_out_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)
