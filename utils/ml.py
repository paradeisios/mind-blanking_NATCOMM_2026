from sklearn.model_selection._split import _RepeatedSplits
from sklearn.model_selection import StratifiedGroupKFold

from imblearn.ensemble import BalancedRandomForestClassifier

from julearn.pipeline import PipelineCreator

from xgboost import XGBClassifier

import pandas as pd


class RepeatedStratifiedGroupKFold(_RepeatedSplits):
    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None):
        super().__init__(
            StratifiedGroupKFold,
            n_repeats=n_repeats,
            random_state=random_state,
            n_splits=n_splits,
        )


def get_creator(model, n_estimators=1000, random_state=2024):
    creator = PipelineCreator(problem_type="classification", apply_to="*")
    creator.add("zscore")
    match model:
        case "svm":
            creator.add(
                "svm",
                C=[1e-2, 1e-1, 1e1],
                gamma=[1e-2, 1e-1, 1e1],
                kernel=["poly", "rbf", "sigmoid"],
                name=model,
            )
        case "rf":
            creator.add(
                "rf",
                n_estimators=n_estimators,
                criterion=["entropy", "gini"],
                max_depth=[5, 25, 45],
                min_samples_split=[8, 11, 15],
                max_features=[100, 200, 300],
                n_jobs=-1,
                random_state=random_state,
                name=model,
            )

        case "et":
            creator.add(
                "et",
                n_estimators=n_estimators,
                criterion=["entropy", "gini"],
                max_depth=[5, 25, 45],
                min_samples_split=[8, 11, 15],
                max_features=[100, 200, 300],
                n_jobs=-1,
                random_state=random_state,
                name=model,
            )
        case "ada":
            creator.add(
                "ada",
                n_estimators=n_estimators,
                n_jobs=-1,
                random_state=random_state,
                name=model,
            )
        case "xgb":
            creator.add(
                XGBClassifier(),
                n_estimators=n_estimators,
                n_jobs=-1,
                random_state=random_state,
                name=model,
            )
        case "brf":
            creator.add(
                BalancedRandomForestClassifier(),
                criterion=["gini", "entropy"],
                max_depth=[5, 10, 15],
                min_samples_split=[2, 6, 12],
                max_features=[8, 10, 15],
                name=model,
            )

    return creator


def get_pattern_dataset(parcel, pattern_dir, gs, fit):
    files = pattern_dir.glob(
        f"sub-*_parcel_{parcel}_gs_{gs}_fit-events_{fit}_patterns.csv.gz"
    )
    df = pd.concat(
        [pd.read_csv(file, compression="gzip", low_memory=False) for file in files]
    )
    return df
