# %%
from pathlib import Path

import numpy as np
import pandas as pd

# %%
bids_dir = Path("/data/project/mb_monash/bids/")

res_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "with_subcortical"
    / "distances"
    / "results"
)
# %%
files = list(
    res_dir.glob(
        "results_metric-*_cluster-*_parcel-100_gs-False_fit-events-*_lag-*.csv"
    )
)
# %%
print("Examinining many tests signficantly correlated to MB in P1")

c = 0

for file in files:
    df = pd.read_csv(file)
    t_df = df.query(
        "pattern == 'P1' and ((contrast == 'MINDBLANK - ONTASK') or (contrast == 'MINDBLANK - MINDWANDER'))"
    )

    if t_df.empty:
        print(t_df.empty)

    if (t_df["p.value"] < 0.05).sum() != 2:
        c += 1

perc_sign = np.round((len(files) - c) / len(files), 3) * 100
print(f"Out of {len(files)}, {c} were not significant --- {perc_sign} % significant")
# %%
print("Examinining many tests signficantly correlated to Sleepiness in P5")

c = 0

for file in files:
    df = pd.read_csv(file)
    cluster = file.name.split("_")[2].split("-")[-1]
    t_df = df.query(f"pattern == 'P{cluster}' and contrast == 'Sleepy - Alert'")
    if not (t_df["p.value"] < 0.05).any():
        c += 1

perc_sign = np.round((len(files) - c) / len(files), 3) * 100
print(f"Out of {len(files)}, {c} were not significant --- {perc_sign} % significant")
# %%
print(
    "Examinining many tests showed a positive relatiobship in Alert: Mental state in P5"
)

files = [
    f
    for f in res_dir.glob(
        "results_metric-*_cluster-*_parcel-100_gs-False_fit-events-*_lag-*.csv"
    )
    if "manhattan" not in f.name
]

c = 0
for file in files:
    df = pd.read_csv(file)
    cluster = file.name.split("_")[2].split("-")[-1]
    t_df = df.query(
        f"pattern == 'P{cluster}' and ((contrast == 'Alert:MINDBLANK - MINDWANDER') or (contrast == 'Alert:MINDBLANK - ONTASK'))"
    )
    if (t_df["estimate"] < 0).sum() != 2:
        c += 1

perc_sign = np.round((len(files) - c) / len(files), 3) * 100
print(f"Out of {len(files)}, {c} were not significant --- {perc_sign} % significant")
# %%
