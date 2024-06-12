# %%
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import numpy as np

from pathlib import Path

sns.set_context("talk")
sns.set_palette("colorblind")
state = 2024
# %%
bids_dir = Path("/data/project/mb_monash/bids/")
classification_dir = bids_dir / "derivatives" / "analysis" / "classification"

# %%
parcel = 100
lag = 0
sample = "in"

metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]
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
