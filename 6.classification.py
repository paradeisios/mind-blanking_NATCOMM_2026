# %%
from utils.ml import *

from julearn import run_cross_validation
from julearn.utils import configure_logging

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

from pathlib import Path
import pandas as pd

import numpy as np
import scipy.io as sio

import pickle

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

(classification_dir / "dataframes").mkdir(parents=True, exist_ok=True)
(classification_dir / "models").mkdir(parents=True, exist_ok=True)
(classification_dir / "inspectors").mkdir(parents=True, exist_ok=True)


state = 2024
# %%
models = ["svm", "rf", "et", "ada", "xbg", "brf"]
clusters = [100, 300, 600, 1000]
lags = [0, 1, 2]

n_splits = 5
n_repeats = 10

scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%

for model in models:
    for cluster in clusters:
        for lag in lags:

            # DATA IO
            data = sio.loadmat(
                list(pattern_dir.glob(f"Patterns_parcel_{cluster}.mat"))[0]
            )
            patterns = data["Patterns"].T
            subj_id = data["Subject_Pointer"]

            df = pd.DataFrame(
                patterns, columns=[f"conn_{x}" for x in range(patterns.shape[1])]
            )
            df["labels"] = None
            df["subj_id"] = subj_id

            df = df.loc[df["labels"] != "-1"]
            df = df.replace({"labels": {"NORECALL": "MINDBLANK"}})

            # CONFIGURATION
            configure_logging(level="DEBUG")
            inner_cv = StratifiedKFold(
                n_splits=n_splits, random_state=state, shuffle=True
            )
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
                pos_labels=["MINDBLANK"],
                cv=outer_cv,
                data=df,
                model=creator,
                search_params=search_params,
                return_estimator="all",
                return_inspector=True,
                return_train_score=True,
                n_jobs=-1,
                seed=state,
            )

            scores.to_csv(
                classification_dir
                / "dataframes"
                / f"{scores['model'][0]}_mental_in_prediction_scores.csv"
            )

            with open(
                classification_dir
                / "models"
                / f"{scores['model'][0]}_mental_in_prediction_model.pkl",
                "wb",
            ) as f:
                pickle.dump(estimator, f)

            with open(
                classification_dir
                / "inspectors"
                / f"{scores['model'][0]}_mental_in_prediction_inspector.pkl",
                "wb",
            ) as f:
                pickle.dump(inspector, f)

# %%

for model in models:
    for cluster in clusters:
        for lag in lags:

            # DATA IO
            data = sio.loadmat(
                list(pattern_dir.glob(f"Patterns_parcel_{cluster}.mat"))[0]
            )
            patterns = data["Patterns"].T
            subj_id = data["Subject_Pointer"]

            df = pd.DataFrame(
                patterns, columns=[f"conn_{x}" for x in range(patterns.shape[1])]
            )
            df["labels"] = None
            df["subj_id"] = subj_id

            df = df.loc[df["labels"] != "-1"]
            df = df.replace({"labels": {"NORECALL": "MINDBLANK"}})

            # CONFIGURATION
            configure_logging(level="DEBUG")
            inner_cv = StratifiedKFold(
                n_splits=n_splits, random_state=state, shuffle=True
            )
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
                pos_labels=["MINDBLANK"],
                cv=outer_cv,
                data=df,
                model=creator,
                search_params=search_params,
                return_estimator="all",
                return_inspector=True,
                return_train_score=True,
                n_jobs=-1,
                seed=state,
            )

            scores.to_csv(
                classification_dir
                / "dataframes"
                / f"{scores['model'][0]}_alert_in_prediction_scores.csv"
            )

            with open(
                classification_dir
                / "models"
                / f"{scores['model'][0]}_alert_in_prediction_model.pkl",
                "wb",
            ) as f:
                pickle.dump(estimator, f)

            with open(
                classification_dir
                / "inspectors"
                / f"{scores['model'][0]}_alert_in_prediction_inspector.pkl",
                "wb",
            ) as f:
                pickle.dump(inspector, f)
