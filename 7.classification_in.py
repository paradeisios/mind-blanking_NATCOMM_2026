# %%
from utils.ml_helper import *

from julearn import run_cross_validation
from julearn.utils import configure_logging

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

from pathlib import Path
import pandas as pd

import numpy as np
import scipy.io as sio

import pickle

from argparse import ArgumentParser

# %%
parser = ArgumentParser(description="Run classification")
parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=int, help="Parcellation to choose."
)

parser.add_argument(
    "--lag", metavar="lag", nargs=1, type=int, help="Which lag to classify"
)

args = parser.parse_args()
parcel = args.parcel
lag = args.lag

if isinstance(parcel, list):
    parcel = parcel[0]

if isinstance(lag, list):
    lag = lag[0]


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

(classification_dir / f"parcel_{parcel}" / "in" / "dataframes").mkdir(
    parents=True, exist_ok=True
)
(classification_dir / f"parcel_{parcel}" / "in" / "models").mkdir(
    parents=True, exist_ok=True
)
(classification_dir / f"parcel_{parcel}" / "in" / "inspectors").mkdir(
    parents=True, exist_ok=True
)


state = 2024
# %%
models = ["svm", "rf", "et", "ada", "xgb", "brf"]

n_splits = 5
n_repeats = 10

scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%
parcel_pattern_dir = pattern_dir / f"parcel_{100}"
df = get_pattern_dataset(parcel, parcel_pattern_dir, gs=False, fit=True)

# %%
# for model in models:

#     # DATA IO
#     data = df.loc[df[f"mental_lag{lag}"] != "-1"]

#     data["labels"] = data[f"mental_lag{lag}"].str.split("_", expand=True)[0]
#     data = data.replace({"labels": {"NORECALL": "MINDBLANK"}})

#     # CONFIGURATION
#     configure_logging(level="DEBUG")
#     inner_cv = StratifiedKFold(n_splits=n_splits, random_state=state, shuffle=True)
#     outer_cv = RepeatedStratifiedKFold(
#         n_splits=n_repeats, n_repeats=n_repeats, random_state=state
#     )

#     search_params = {
#         "kind": "grid",
#         "cv": inner_cv,
#         "scoring": "roc_auc",
#     }

#     creator = get_creator(model)

#     scores, estimator, inspector = run_cross_validation(
#         X=X,
#         y="labels",
#         X_types=X_types,
#         scoring=scoring_metrics,
#         pos_labels=["MINDBLANK"],
#         cv=outer_cv,
#         data=data,
#         model=creator,
#         search_params=search_params,
#         return_estimator="all",
#         return_inspector=True,
#         return_train_score=True,
#         n_jobs=20,
#         seed=state,
#     )

#     scores.to_csv(
#         classification_dir
#         / f"parcel_{parcel}"
#         / "in"
#         / "dataframes"
#         / f"{model}_in_sample_classify_mental_lag_{lag}_parcel_{parcel}_scores.csv"
#     )

#     with open(
#         classification_dir
#         / f"parcel_{parcel}"
#         / "in"
#         / "models"
#         / f"{model}_in_sample_classify_mental_lag_{lag}_parcel_{parcel}_model.pkl",
#         "wb",
#     ) as f:
#         pickle.dump(estimator, f)

#     with open(
#         classification_dir
#         / f"parcel_{parcel}"
#         / "in"
#         / "inspectors"
#         / f"{model}_in_sample_classify_mental_lag_{lag}_parcel_{parcel}_inspector.pkl",
#         "wb",
#     ) as f:
#         pickle.dump(inspector, f)

# %%

for model in models:

    # DATA IO
    data = df.loc[df[f"alert_lag{lag}"] != "-1"]

    data["labels"] = data[f"alert_lag{lag}"].str.split("_", expand=True)[0]
    data = data.loc[data["labels"] != "-1"]
    data = data.replace({"labels": {"ExAlert": "Alert", "ExSleepy": "Sleepy"}})

    # CONFIGURATION
    configure_logging(level="DEBUG")
    inner_cv = StratifiedKFold(n_splits=n_splits, random_state=state, shuffle=True)
    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_repeats, n_repeats=n_repeats, random_state=state
    )

    search_params = {
        "kind": "grid",
        "cv": inner_cv,
        "scoring": "roc_auc",
    }

    creator = get_creator(model)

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
    )

    scores.to_csv(
        classification_dir
        / f"parcel_{parcel}"
        / "in"
        / "dataframes"
        / f"{model}_in_sample_classify_alert_lag_{lag}_parcel_{parcel}_scores.csv"
    )

    with open(
        classification_dir
        / f"parcel_{parcel}"
        / "in"
        / "models"
        / f"{model}_in_sample_classify_alert_lag_{lag}_parcel_{parcel}_model.pkl",
        "wb",
    ) as f:
        pickle.dump(estimator, f)

    with open(
        classification_dir
        / f"parcel_{parcel}"
        / "in"
        / "inspectors"
        / f"{model}_in_sample_classify_alert_lag_{lag}_parcel_{parcel}_inspector.pkl",
        "wb",
    ) as f:
        pickle.dump(inspector, f)
