# %%
from julearn import run_cross_validation
from julearn.pipeline import PipelineCreator
from julearn.utils import configure_logging

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from imblearn.ensemble import BalancedRandomForestClassifier

from pathlib import Path
import pandas as pd

import numpy as np
import scipy.io as sio

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

classification_dir.mkdir(parents=True, exist_ok=True)

state = 2024
# %%
R = 100
lag = 0

data = sio.loadmat(list(pattern_dir.glob(f"Patterns_parcel_{R}_lag_{lag}.mat"))[0])
patterns = data["Patterns"].T
labels = data["Report_Pointer"][0]
labels = [x[0].split("_")[0] if x != "-1" else x[0] for x in labels]
subj_id = data["Subject_Pointer"]

df = pd.DataFrame(patterns, columns=[f"conn_{x}" for x in range(patterns.shape[1])])
df["labels"] = labels
df["subj_id"] = subj_id

df = df.loc[df["labels"] != "-1"]
df = df.replace({"labels": {"NORECALL": "MINDBLANK"}})


# %%
configure_logging(level="DEBUG")

inner_cv = StratifiedKFold(n_splits=2, random_state=state, shuffle=True)
outer_cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=state)

search_params = {
    "kind": "grid",
    "cv": inner_cv,  # to speed up the example
    "scoring": "f1",
}


X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}
scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    "svm",
    C=[
        1e-1,
        1e1,
    ],
    gamma=[1e-1],
    # kernel=["poly", "rbf", "sigmoid"],
    kernel=["rbf"],
    name="svm",
)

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

# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(),
    max_depth=[5, 10, 15],
    min_samples_split=[2, 6, 12],
    max_features=[8, 10, 15],
    name="brf",
)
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
# %%
from julearn.prepare import prepare_input_data
from julearn.inspect import preprocess

import shap

# %%
df_X, y, df_groups, X_types = prepare_input_data(
    X=X, y="labels", df=df, pos_labels="MINDBLANK", X_types=X_types, groups=None
)
df_preprocess = preprocess(
    estimator.best_estimator_,
    X=df_X.columns,
    data=df,
    until="zscore",
)

explainer = shap.Explainer(estimator.best_estimator_[-1].model)
shap_values = explainer(df_preprocess)


# %%
vals = shap_values[:, :, 0].values
magnitude = np.abs(vals).mean(0)
idx = np.where(np.tril(np.ones((R, R)), k=-1))
patts = np.zeros((R, R, 1))
patts[:, :][idx] = magnitude
patts[:, :] = patts[:, :] + patts[:, :].T
sns.heatmap(patts, cmap="RdBu_r", square=True, cbar=False)
