# %%
from utils.ml_helper import *

from pathlib import Path

import pickle

import pandas as pd
import numpy as np
import scipy.io as sio

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "kmeans"
distances_dir = bids_dir / "derivatives" / "analysis" / "distances"

distances_dir.mkdir(parents=True, exist_ok=True)

parcels = [100]
lags = [0, 1, 2]
clusters = [3, 4, 5, 6, 7]

gs = False
fit_events = [True, False]

parcel = 100


# %%
for fit in fit_events:
    # kmeans = kmeans_dir / f"corrected_patterns_parcel_{parcel}_cluster_{cluster}.mat"
    # model = sio.loadmat(kmeans)

    # conn = df.filter(like="conn")
    # labels = model["pattern_labels"]
    # rates = np.unique(labels, return_counts=True)[1] / np.sum(
    #     np.unique(labels, return_counts=True)[1]
    # )
    # T = conn.shape[0]
    parcel_pattern_dir = (
        pattern_dir / f"parcel_{100}" / f"gs_{gs}" / f"fit_events_{fit}"
    )
    df = get_pattern_dataset(parcel, pattern_dir, gs=gs, fit=fit)
    df = df.reset_index()
    conn = df.filter(like="conn")

    for cluster in clusters:

        print(fit, cluster)

        with open(
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"kmeans_model_parcel_{parcel}_k_{cluster}_gs_{gs}_fit_events_{fit}.pkl",
            "rb",
        ) as f:
            model = pickle.load(f)

        labels = model.labels_
        rates = np.unique(labels, return_counts=True)[1] / np.sum(
            np.unique(labels, return_counts=True)[1]
        )
        T = conn.shape[0]
        dfs = []
        for ii in range(T):
            vec = conn.iloc[ii, :].values
            for jj in range(cluster):
                PATT = model.cluster_centers_[jj, :]
                d_euc = np.linalg.norm(vec - PATT, ord=2)
                d_cos = (np.sum(vec * PATT)) / (
                    np.linalg.norm(vec) * np.linalg.norm(PATT)
                )
                d_norm = d_euc * rates[jj]

                tmp_df = pd.DataFrame(
                    {
                        "subject": [df["sub"].iloc[ii]],
                        "run": [df["run"].iloc[ii]],
                        "label": model.labels_[ii],
                        "centroid": "P" + str(jj),
                        "euc_dist": d_euc,
                        "cos_dist": d_cos,
                        "norm_euc": d_norm,
                        "mental_lag0": (
                            df["mental_lag0"].iloc[ii]
                            if str(df["mental_lag0"].iloc[ii]) == "-1"
                            else df["mental_lag0"].iloc[ii].split("_")[0]
                        ),
                        "mental_lag1": (
                            df["mental_lag1"].iloc[ii]
                            if str(df["mental_lag1"].iloc[ii]) == "-1"
                            else df["mental_lag1"].iloc[ii].split("_")[0]
                        ),
                        "mental_lag2": (
                            df["mental_lag2"].iloc[ii]
                            if str(df["mental_lag2"].iloc[ii]) == "-1"
                            else df["mental_lag2"].iloc[ii].split("_")[0]
                        ),
                        "alert_lag0": (
                            df["alert_lag0"].iloc[ii]
                            if str(df["alert_lag0"].iloc[ii]) == "-1"
                            else df["alert_lag0"].iloc[ii].split("_")[0]
                        ),
                        "alert_lag1": (
                            df["alert_lag1"].iloc[ii]
                            if str(df["alert_lag1"].iloc[ii]) == "-1"
                            else df["alert_lag1"].iloc[ii].split("_")[0]
                        ),
                        "alert_lag2": (
                            df["alert_lag2"].iloc[ii]
                            if str(df["alert_lag2"].iloc[ii]) == "-1"
                            else df["alert_lag2"].iloc[ii].split("_")[0]
                        ),
                    }
                )
                dfs.append(tmp_df)
        #         res = res.append(tmp_df, ignore_index=True)
        # res = res.drop(0)

        res = pd.concat(dfs)
        res = res.replace("NORECALL", "MINDBLANK")

        (distances_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}").mkdir(
            exist_ok=True, parents=True
        )

        res.to_csv(
            distances_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"distances_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit-events_{fit}.csv"
        )

# %%
