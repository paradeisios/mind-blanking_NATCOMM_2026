# %%
from utils.ml_helper import *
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
parcel = 100
# lags = [0,1,2]
# gs_opt=[False]
# fit_options=[True,False]

lags = [2]
gs_opt = [False]
fit_options = [False]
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


state = 2024
# %%
models = ["rf", "et", "ada", "xgb", "brf", "dummy"]

n_splits = 5
n_repeats = 10

scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%

for gs in gs_opt:
    for fit in fit_options:
        for lag in lags:
            for model in models:

                df = get_pattern_dataset(
                    parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit
                )
                # DATA IO
                data = df.loc[df[f"mental_lag{lag}"] != "-1"]

                data["labels"] = data[f"mental_lag{lag}"].str.split("_", expand=True)[0]
                data = data.replace({"labels": {"NORECALL": "MINDBLANK"}})
                data["id"] = pd.factorize(data["sub"])[0]

                # CONFIGURATION
                configure_logging(level="DEBUG")
                inner_cv = StratifiedGroupKFold(
                    n_splits=n_splits, random_state=state, shuffle=True
                )
                outer_cv = RepeatedStratifiedGroupKFold(
                    n_splits=n_splits, n_repeats=n_repeats, random_state=state
                )

                search_params = {
                    "kind": "bayes",
                    "cv": inner_cv,
                    "scoring": "f1",
                    "n_iter": 50,
                }

                creator = get_creator(model)

                scores, estimator, inspector = run_cross_validation(
                    X=X,
                    y="labels",
                    X_types=X_types,
                    scoring=scoring_metrics,
                    pos_labels=["MINDBLANK"],
                    cv=outer_cv,
                    data=data,
                    model=creator,
                    search_params=search_params,
                    return_estimator="all",
                    return_inspector=True,
                    return_train_score=True,
                    groups="id",
                    n_jobs=20,
                    seed=state,
                    verbose=30,
                )

                scores["model"] = model

                scores.to_csv(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "out"
                    / "dataframes"
                    / f"{model}_out_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
                )

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "out"
                    / "models"
                    / f"{model}_out_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl",
                    "wb",
                ) as f:
                    pickle.dump(estimator, f)

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "out"
                    / "inspectors"
                    / f"{model}_out_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_inspector.pkl",
                    "wb",
                ) as f:
                    pickle.dump(inspector, f)

# %%
for gs in gs_opt:
    for fit in fit_options:
        for lag in lags:
            for model in models:

                df = get_pattern_dataset(
                    parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit
                )

                # DATA IO
                data = df.loc[df[f"alert_lag{lag}"] != "-1"]

                data["labels"] = data[f"alert_lag{lag}"].str.split("_", expand=True)[0]
                data = data.replace(
                    {"labels": {"ExSleepy": "Sleepy", "ExAlert": "Alert"}}
                )
                data["id"] = pd.factorize(data["sub"])[0]

                # CONFIGURATION
                configure_logging(level="DEBUG")
                inner_cv = StratifiedGroupKFold(
                    n_splits=n_splits, random_state=state, shuffle=True
                )
                outer_cv = RepeatedStratifiedGroupKFold(
                    n_splits=n_splits, n_repeats=n_repeats, random_state=state
                )

                search_params = {
                    "kind": "bayes",
                    "cv": inner_cv,
                    "scoring": "f1",
                    "n_iter": 50,
                }

                creator = get_creator(model)

                scores, estimator, inspector = run_cross_validation(
                    X=X,
                    y="labels",
                    X_types=X_types,
                    scoring=scoring_metrics,
                    pos_labels=["Alert"],
                    cv=outer_cv,
                    data=data,
                    model=creator,
                    search_params=search_params,
                    return_estimator="all",
                    return_inspector=True,
                    return_train_score=True,
                    groups="id",
                    n_jobs=20,
                    seed=state,
                    verbose=30,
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
