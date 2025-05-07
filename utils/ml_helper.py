# %%
import itertools

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.model_selection._split import _RepeatedSplits
from sklearn.model_selection import StratifiedGroupKFold
from imblearn.ensemble import BalancedRandomForestClassifier
from julearn.pipeline import PipelineCreator
from julearn.prepare import prepare_input_data
from julearn.inspect import preprocess
from xgboost import XGBClassifier
from skopt.space import Real, Integer, Categorical

# %%
STATE = 2024
N_SPLITS = 5
N_REPEATS = 10
METRICS = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]


# %%
class RepeatedStratifiedGroupKFold(_RepeatedSplits):
    def __init__(self, *, n_splits=5, n_repeats=10, random_state=2024):
        super().__init__(
            StratifiedGroupKFold,
            n_repeats=n_repeats,
            random_state=random_state,
            n_splits=n_splits,
        )


def get_creator(model, random_state=2024):
    creator = PipelineCreator(problem_type="classification", apply_to="*")
    creator.add("zscore")
    match model:
        case "svm":
            creator.add(
                "svm",
                C=Real(1e-5, 1e3, prior="log-uniform"),
                gamma=Real(1e-5, 1, prior="log-uniform"),
                kernel=Categorical(["sigmoid", "poly"]),
                name=model,
            )
        case "rf":
            creator.add(
                "rf",
                n_estimators=100,
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                random_state=random_state,
                name=model,
            )

        case "et":
            creator.add(
                "et",
                n_estimators=100,
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                random_state=random_state,
                name=model,
            )
        case "ada":
            creator.add(
                "adaboost",
                n_estimators=100,
                learning_rate=Real(1e-3, 1, prior="log-uniform"),
                random_state=random_state,
                name=model,
            )
        case "xgb":
            creator.add(
                XGBClassifier(),
                n_estimators=100,
                learning_rate=Real(1e-3, 1, prior="log-uniform"),
                min_child_weight=Integer(1, 10),
                random_state=random_state,
                name=model,
            )
        case "brf":
            creator.add(
                BalancedRandomForestClassifier(),
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                name=model,
            )
        case "dummy":
            creator.add(
                "dummy",
                strategy="stratified",
                name="dummy",
            )
        case "test":
            creator.add(
                "rf",
                name="test",
            )

    return creator


def calculate_confidence_interval(data, confidence_level=0.95):

    sample_mean = np.mean(data)
    sample_std = np.std(data, ddof=1)  # Use ddof=1 for sample standard deviation
    n = len(data)
    sem = sample_std / np.sqrt(n)
    z_critical = stats.norm.ppf((1 + confidence_level) / 2)
    margin_of_error = z_critical * sem
    confidence_interval = (sample_mean - margin_of_error, sample_mean + margin_of_error)

    return confidence_interval


def get_shap_magnitude(df, pos_label, model, X, X_types):

    df_X, y, df_groups, X_types = prepare_input_data(
        X=X, y=f"labels", df=df, pos_labels=pos_label, X_types=X_types, groups=None
    )

    df_preprocess = preprocess(
        model.best_estimator_,
        X=df_X.columns,
        data=df,
        until="zscore",
    )

    explainer = shap.Explainer(model.best_estimator_[-1])
    shap_values = explainer(df_preprocess)
    vals = shap_values[:, :, 0].values
    magnitude = np.abs(vals).mean(0)

    return magnitude


def generate_importance_df(pattern, lims):
    network_pairs = list(itertools.combinations_with_replacement(lims.keys(), 2))
    res = {}
    for pair in network_pairs:

        start1, end1 = lims[pair[0]]
        start2, end2 = lims[pair[1]]

        if pair[0] == pair[1]:

            vals = pattern[start1:end1, start2:end2]
            submatrix = vals[np.tril_indices_from(vals, k=-1)]

            res[f"{pair[0]}-{pair[1]}"] = submatrix.mean()

        else:
            start1, end1 = lims[pair[0]]
            start2, end2 = lims[pair[1]]

            res[f"{pair[0]}-{pair[1]}"] = pattern[start1:end1, start2:end2].mean()

    shap_df = pd.DataFrame({"Networks": res.keys(), "SHAP": res.values()}).sort_values(
        by="SHAP", ascending=False
    )

    return shap_df


def remap_networks(network):
    barplot_remapper = {
        "Default": "DN",
        "DorsAttn": "DA",
        "SalVentAttn": "VA",
        "Cont": "CN",
        "Limbic": "LM",
        "SomMot": "SM",
        "Vis": "VS",
        "Subcort": "SC",
    }
    parts = network.split("-")
    remapped_parts = [barplot_remapper.get(part, part) for part in parts]
    return "-".join(remapped_parts)
