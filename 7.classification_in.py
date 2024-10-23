# %%
from utils.ml_helper import *
from utils.io import get_pattern_dataset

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

                # CONFIGURATION
                configure_logging(level="DEBUG")
                inner_cv = StratifiedKFold(
                    n_splits=n_splits, random_state=state, shuffle=True
                )
                outer_cv = RepeatedStratifiedKFold(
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
                    n_jobs=20,
                    seed=state,
                    verbose=30,
                )

                scores["model"] = model

                scores.to_csv(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "dataframes"
                    / f"{model}_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
                )

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "models"
                    / f"{model}_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl",
                    "wb",
                ) as f:
                    pickle.dump(estimator, f)

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "inspectors"
                    / f"{model}_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_inspector.pkl",
                    "wb",
                ) as f:
                    pickle.dump(inspector, f)

# %%
for gs in gs_opt:
    for fit in fit_options:
        for lag in lags:
            for model in models:
                # DATA IO
                data = df.loc[df[f"alert_lag{lag}"] != "-1"]

                data["labels"] = data[f"alert_lag{lag}"].str.split("_", expand=True)[0]
                data = data.replace(
                    {"labels": {"ExAlert": "Alert", "ExSleepy": "Sleepy"}}
                )

                # CONFIGURATION
                configure_logging(level="DEBUG")
                inner_cv = StratifiedKFold(
                    n_splits=n_splits, random_state=state, shuffle=True
                )
                outer_cv = RepeatedStratifiedKFold(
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
                    n_jobs=20,
                    seed=state,
                    verbose=30,
                )
                scores["model"] = model

                scores.to_csv(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "dataframes"
                    / f"{model}_in_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
                )

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "models"
                    / f"{model}_in_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl",
                    "wb",
                ) as f:
                    pickle.dump(estimator, f)

                with open(
                    classification_dir
                    / f"parcel_{parcel}"
                    / "in"
                    / "inspectors"
                    / f"{model}_in_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_inspector.pkl",
                    "wb",
                ) as f:
                    pickle.dump(inspector, f)

# %%
import seaborn as sns
import matplotlib.pyplot as plt
import shap
from julearn.prepare import prepare_input_data
from julearn.inspect import preprocess
import itertools

# %%
lag = 2
gs = False
fit = False
parcel = 100

data_df = get_pattern_dataset(parcel=parcel, pattern_dir=pattern_dir, gs=gs, fit=fit)
# %%
mental_in = list(
    classification_dir.glob(
        f"**/*_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
    )
)
dfs = []
for fname in mental_in:
    df = pd.read_csv(fname)
    df["model"] = fname.name.split("_")[0]
    dfs.append(df)
mental_df = pd.concat(dfs)
mental_order = (
    mental_df.groupby("model")["test_balanced_accuracy"]
    .mean()
    .sort_values(ascending=False)
    .index
)

mental_model = mental_order[0]
best_mental_path = (
    classification_dir
    / f"parcel_{parcel}"
    / "in"
    / "models"
    / f"{mental_model}_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl"
)
with open(best_mental_path, "rb") as f:
    mental_model = pickle.load(f)

data_df["labels"] = data_df[f"mental_lag{lag}"].str.split("_", expand=True)[0]
data_df = data_df.replace({"labels": {"NORECALL": "MINDBLANK"}})

df_X, y, df_groups, X_types = prepare_input_data(
    X=X, y=f"labels", df=data_df, pos_labels="MINDBLANK", X_types=X_types, groups=None
)
df_preprocess = preprocess(
    mental_model.best_estimator_,
    X=df_X.columns,
    data=data_df,
    until="zscore",
)

explainer = shap.Explainer(mental_model.best_estimator_[-1].model)
shap_values = explainer(df_preprocess)
vals = shap_values[:, :, 0].values
magnitude = np.abs(vals).mean(0)

atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

idx = np.where(np.tril(np.ones((100, 100)), k=-1))
shap_pattern = np.zeros((100, 100))

shap_pattern[:, :][idx] = magnitude
shap_pattern[:, :] = shap_pattern[:, :] + shap_pattern[:, :].T

order_file = (
    atlas_dir
    / "without_subcortical"
    / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.tsv"
)
order = pd.read_csv(order_file, sep="\t")

networks = [
    "Default",
    "DorsAttn",
    "SalVentAttn",
    "Cont",
    "Limbic",
    "SomMot",
    "Vis",
]
# fix ordering
new_order = []
inds = {}
curr = 0
lims = {}
for network in networks:
    new = order["name"].loc[order["name"].str.contains(network)].index.values
    new_order.append(new)
    inds[network] = int(len(new) / 2) + curr
    lims[network] = [curr, len(new) + curr]
    curr += len(new)
new_order = np.concatenate(new_order)

shap_pattern = shap_pattern[new_order, :][:, new_order]

network_pairs = list(itertools.combinations_with_replacement(lims.keys(), 2))

res = {}
for pair in network_pairs:

    start1, end1 = lims[pair[0]]
    start2, end2 = lims[pair[1]]

    if pair[0] == pair[1]:

        vals = shap_pattern[start1:end1, start2:end2]
        submatrix = vals[np.tril_indices_from(vals, k=-1)]

        res[f"{pair[0]}-{pair[1]}"] = submatrix.mean()

    else:
        start1, end1 = lims[pair[0]]
        start2, end2 = lims[pair[1]]

        res[f"{pair[0]}-{pair[1]}"] = shap_pattern[start1:end1, start2:end2].mean()

shap_df = pd.DataFrame({"Networks": res.keys(), "SHAP": res.values()})

order = shap_df.sort_values(by="SHAP", ascending=False)["Networks"]


# %%
alert_in = list(
    classification_dir.glob(
        f"**/*_in_sample_classify_alert_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_scores.csv"
    )
)
dfs = []
for fname in alert_in:
    df = pd.read_csv(fname)
    df["model"] = fname.name.split("_")[0]
    dfs.append(df)
alert_df = pd.concat(dfs)
alert_order = (
    alert_df.groupby("model")["test_balanced_accuracy"]
    .mean()
    .sort_values(ascending=False)
    .index
)


# %%
f, a = plt.subplots(2, 2, figsize=(12, 6))

sns.swarmplot(
    data=mental_df,
    x="model",
    y="test_balanced_accuracy",
    order=mental_order,
    ax=a[0, 0],
)
a[0, 0].set_ylabel("Balanced Accuracy", fontsize=14)
a[0, 0].set_xlabel("")
a[0, 0].tick_params(which="both", labelsize=12)
a[0, 0].set_xticklabels([label.upper() for label in mental_order])
a[0, 0].set_title(f"Best classifier for MB: {mental_order[0].upper()} ", fontsize=14)
a[0, 0].set_ylim([0.4, 0.8])

sns.swarmplot(
    data=alert_df, x="model", y="test_balanced_accuracy", order=alert_order, ax=a[0, 1]
)
a[0, 1].set_ylabel("")
a[0, 1].set_xlabel("")
a[0, 1].tick_params(which="both", labelsize=12)
a[0, 1].set_xticklabels([label.upper() for label in alert_order])
a[0, 1].set_title(f"Best classifier for SLEEPY: {alert_order[0].upper()} ", fontsize=14)
a[0, 1].set_ylim([0.4, 0.8])
# %%

# best_model = "brf"

# best_model_path = (
#     classification_dir
#     / f"parcel_{parcel}"
#     / "in"
#     / "models"
#     / f"{best_model}_in_sample_classify_mental_gs_{gs}_fit_{fit}_lag_{lag}_parcel_{parcel}_model.pkl"
# )

# with open(best_model_path, "rb") as f:
#     model = pickle.load(f)

# # DATA IO
# data = df.loc[df[f"mental_lag{lag}"] != "-1"]

# data["labels"] = data[f"mental_lag{lag}"].str.split("_", expand=True)[0]
# data = data.replace({"labels": {"NORECALL": "MINDBLANK"}})

# df_X, y, df_groups, X_types = prepare_input_data(
#     X=X, y=f"labels", df=data, pos_labels="MINDBLANK", X_types=X_types, groups=None
# )
# df_preprocess = preprocess(
#     model.best_estimator_,
#     X=df_X.columns,
#     data=data,
#     until="zscore",
# )

# explainer = shap.Explainer(model.best_estimator_[-1].model)
# shap_values = explainer(df_preprocess)
# vals = shap_values[:, :, 0].values
# magnitude = np.abs(vals).mean(0)

# #%%
# atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

# idx = np.where(np.tril(np.ones((100, 100)), k=-1))
# shap_pattern = np.zeros((100, 100))

# shap_pattern[:, :][idx] = magnitude
# shap_pattern[:, :] = shap_pattern[:, :] + shap_pattern[:, :].T

# order_file = (
#     atlas_dir
#     / "without_subcortical"
#     / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.tsv"
# )
# order = pd.read_csv(order_file, sep="\t")

# networks = [
#     "Default",
#     "DorsAttn",
#     "SalVentAttn",
#     "Cont",
#     "Limbic",
#     "SomMot",
#     "Vis",
# ]
# # fix ordering
# new_order = []
# inds = {}
# curr = 0
# lims = {}
# for network in networks:
#     new = order["name"].loc[order["name"].str.contains(network)].index.values
#     new_order.append(new)
#     inds[network] = int(len(new) / 2) + curr
#     lims[network] = [curr, len(new) + curr]
#     curr += len(new)
# new_order = np.concatenate(new_order)

# shap_pattern = shap_pattern[new_order, :][:, new_order]


# # %%
# import itertools
# network_pairs = list(itertools.combinations_with_replacement(lims.keys(), 2))

# res = {}
# for pair in network_pairs:

#     start1, end1 = lims[pair[0]]
#     start2, end2 = lims[pair[1]]

#     if pair[0] == pair[1]:

#         vals = shap_pattern[start1:end1,start2:end2]
#         submatrix = vals[np.tril_indices_from(vals, k=-1)]

#         res[f"{pair[0]}-{pair[1]}"] = submatrix.mean()

#     else:
#         start1, end1 = lims[pair[0]]
#         start2, end2 = lims[pair[1]]

#         res[f"{pair[0]}-{pair[1]}"] = shap_pattern[start1:end1,start2:end2].mean()

# shap_df = pd.DataFrame({"Networks":res.keys(),
#                         "SHAP":res.values()})

# order = shap_df.sort_values(by="SHAP",ascending=False)["Networks"]
# sns.barplot(data=shap_df,x="SHAP",y="Networks",order=order)
# # %%

# %%
