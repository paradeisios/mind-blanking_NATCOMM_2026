# %%
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import numpy as np

from pathlib import Path

import pickle
import shap
from julearn.prepare import prepare_input_data
from julearn.inspect import preprocess

sns.set_context("talk")
sns.set_palette("colorblind")
state = 2024


# %%
bids_dir = Path("/data/project/mb_monash/bids/")
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

# %%
parcel = 100
true_parcel = parcel + 19
lag = 0
sample = "in"

gs = False
fit = True

X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

networks = [
    "Default",
    "DorsAttn",
    "SalVentAttn",
    "Cont",
    "Limbic",
    "SomMot",
    "Vis",
    "Subcort",
]
plot_names = ["DMN", "DAttn", "VAttn", "Contr", "Limb", "SM", "Vis", "SubCort"]

# %%
scores_files = (
    classification_dir / f"parcel_{parcel}" / f"{sample}" / "dataframes"
).glob(f"*_{sample}_sample_classify_mental_lag_{lag}_parcel_{parcel}_scores.csv")

dfs = []
for file in scores_files:
    classifier_name = file.name.partition("_")[0]
    df = pd.read_csv(file)
    df = df[[col for col in df.columns if any(sub in col for sub in metrics)]]
    df_melt = pd.melt(df, var_name="var", value_name="scores")
    df_melt["train/test"] = df_melt["var"].str.split("_", expand=True)[0]
    df_melt["metric"] = [
        x[1] if len(x) == 2 else "_".join([x[1], x[2]])
        for x in df_melt["var"].str.split("_")
    ]
    df_melt["classifier"] = classifier_name
    dfs.append(df_melt)

to_plot = pd.concat(dfs)
# %%
f, a = plt.subplots(figsize=(7, 5))
order = (
    to_plot.loc[
        (to_plot["metric"] == "balanced_accuracy") & (to_plot["train/test"] == "test")
    ]
    .groupby("classifier")
    .mean()
    .sort_values(by="scores", ascending=False)
    .index
)
sns.swarmplot(
    data=to_plot.loc[
        (to_plot["metric"] == "balanced_accuracy") & (to_plot["train/test"] == "test")
    ],
    x="classifier",
    y="scores",
    ax=a,
    order=order,
)
a.set_xlabel("")
a.set_ylabel("")
a.set_title(f"Parcel: {parcel}, Lag: {lag}")
f.tight_layout()


# %%
best_model = "brf"

best_model_path = (
    classification_dir
    / f"parcel_{parcel}"
    / "in"
    / "models"
    / f"{best_model}_in_sample_classify_mental_lag_{lag}_parcel_{parcel}_model.pkl"
)

with open(best_model_path, "rb") as f:
    model = pickle.load(f)

files = (pattern_dir / f"parcel_{parcel}").glob(
    f"sub-*_parcel_{parcel}_gs_{gs}_fit-events_{fit}_patterns.csv.gz"
)
df = pd.concat(
    [pd.read_csv(file, compression="gzip", low_memory=False) for file in files]
)

data = df.loc[df[f"mental_lag{lag}"] != "-1"]

data["labels"] = data[f"mental_lag{lag}"].str.split("_", expand=True)[0]
data = data.replace({"labels": {"NORECALL": "MINDBLANK"}})

df_X, y, df_groups, X_types = prepare_input_data(
    X=X, y=f"labels", df=data, pos_labels="MINDBLANK", X_types=X_types, groups=None
)
df_preprocess = preprocess(
    model.best_estimator_,
    X=df_X.columns,
    data=data,
    until="zscore",
)

explainer = shap.Explainer(model.best_estimator_[-1].model)
shap_values = explainer(df_preprocess)
vals = shap_values[:, :, 0].values
magnitude = np.abs(vals).mean(0)

# %%
idx = np.where(np.tril(np.ones((true_parcel, true_parcel)), k=-1))
shap_pattern = np.zeros((true_parcel, true_parcel))

shap_pattern[:, :][idx] = magnitude
shap_pattern[:, :] = shap_pattern[:, :] + shap_pattern[:, :].T
# %%
order_file = (
    atlas_dir
    / "with_subcortical"
    / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks19Subcortical_dseg.tsv"
)
order = pd.read_csv(order_file, sep="\t")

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

# %%
f, a = plt.subplots()
sns.heatmap(shap_pattern, cmap="Blues", ax=a)
a.set_yticks(list(inds.values()), plot_names)
a.set_xticks(list(inds.values()), plot_names)

a.tick_params(axis="both", which="major", labelsize=12)

a.set_xticklabels(a.get_xticklabels(), rotation=45)
a.set_yticklabels(a.get_yticklabels(), rotation=15)

# add square boxes to track networks
for network in lims.keys():
    a.hlines(
        lims[network][0],
        lims[network][0],
        lims[network][1],
        color="k",
        linewidth=2,
    )
    a.hlines(
        lims[network][1],
        lims[network][0],
        lims[network][1],
        color="k",
        linewidth=2,
    )
    a.vlines(
        lims[network][0],
        lims[network][0],
        lims[network][1],
        color="k",
        linewidth=2,
    )
    a.vlines(
        lims[network][1],
        lims[network][0],
        lims[network][1],
        color="k",
        linewidth=2,
    )
# %%
for