# %%
from sklearn.model_selection._split import _RepeatedSplits
from sklearn.model_selection import StratifiedGroupKFold

from imblearn.ensemble import BalancedRandomForestClassifier

from julearn.pipeline import PipelineCreator

from xgboost import XGBClassifier

import numpy as np
import pandas as pd

# %%


class RepeatedStratifiedGroupKFold(_RepeatedSplits):
    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None):
        super().__init__(
            StratifiedGroupKFold,
            n_repeats=n_repeats,
            random_state=random_state,
            n_splits=n_splits,
        )


def get_creator(model, random_state=2024):
    creator = PipelineCreator(problem_type="classification", apply_to="*")
    creator.add("zscore")
    creator.add(
        "cbpm",
        significance_threshold=1e-3,
    )
    match model:
        case "svm":
            creator.add(
                "svm",
                C=(1e-5, 1e3, "log-uniform"),
                gamma=(1e-5, 1, "log-uniform"),
                kernel=["sigmoid", "poly"],
                name=model,
            )
        case "rf":
            creator.add(
                "rf",
                n_estimators=100,
                criterion=["entropy", "gini"],
                max_depth=(5, 100, "uniform"),
                max_features=(0.1, 0.9, "uniform"),
                random_state=random_state,
                name=model,
            )

        case "et":
            creator.add(
                "et",
                n_estimators=100,
                criterion=["entropy", "gini"],
                max_depth=(5, 100, "uniform"),
                max_features=(0.1, 0.9, "uniform"),
                random_state=random_state,
                name=model,
            )
        case "ada":
            creator.add(
                "adaboost",
                n_estimators=100,
                learning_rate=(1e-3, 1, "log-uniform"),
                random_state=random_state,
                name=model,
            )
        case "xgb":
            creator.add(
                XGBClassifier(),
                n_estimators=100,
                learning_rate=(1e-3, 1, "log-uniform"),
                min_child_weight=(1, 10, "uniform"),
                random_state=random_state,
                name=model,
            )
        case "brf":
            creator.add(
                BalancedRandomForestClassifier(),
                criterion=["entropy", "gini"],
                max_depth=(5, 100, "uniform"),
                max_features=(0.1, 0.9, "uniform"),
                name=model,
            )
        case "dummy":
            creator.add(
                "dummy",
                strategy="stratified",
                name="dummy",
            )

    return creator
