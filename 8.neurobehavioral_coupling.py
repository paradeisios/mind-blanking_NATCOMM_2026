# %%
from utils.io import *
from utils.distance_metrics import *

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

metric_names = ["cosine", "manhattan", "euclidean"]

# %%
for metric_name in metric_names:
    metric = get_kmeans_metric(metric_name)

    for fit in fit_events:

        parcel_pattern_dir = (
            pattern_dir / f"parcel_{100}" / f"gs_{gs}" / f"fit_events_{fit}"
        )
        df = get_pattern_dataset(parcel, pattern_dir, gs=gs, fit=fit)
        df = df.reset_index()
        conn = df.filter(like="conn")

        for cluster in clusters:

            print(metric_name, fit, cluster)

            kmeans_file = (
                kmeans_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_{fit}"
                / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
            )

            mat = sio.loadmat(kmeans_file)
            cluster_vals = mat[f"cluster_{cluster}"][0][0][-1]

            T = conn.shape[0]

            dfs = []

            for ii in range(T):

                vec = conn.iloc[ii, :].values

                for jj in range(cluster):

                    PATT = cluster_vals[jj]

                    value = metric.get_function()(vec, PATT)

                    tmp_df = pd.DataFrame(
                        {
                            "subject": [df["sub"].iloc[ii]],
                            "run": [df["run"].iloc[ii]],
                            "centroid": "P" + str(jj),
                            f"{metric_name}": value,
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

            res = pd.concat(dfs)
            res = res.replace(
                {"ExAlert": "Alert", "ExSleepy": "Sleepy", "NORECALL": "MINDBLANK"}
            )

            (
                distances_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
            ).mkdir(exist_ok=True, parents=True)

            res.to_csv(
                distances_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"distances_metric_{metric_name}_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit-events_{fit}.csv",
                index=None,
            )


# %%
#Replication check of Mortaheb, 2022

metric_name = "euclidean"
coupling_metric = "cosine_similarity"

cmetric = get_kmeans_metric(coupling_metric)

for fit in fit_events:

    parcel_pattern_dir = (
        pattern_dir / f"parcel_{100}" / f"gs_{gs}" / f"fit_events_{fit}"
    )
    df = get_pattern_dataset(parcel, pattern_dir, gs=gs, fit=fit)
    df = df.reset_index()
    conn = df.filter(like="conn")

    for cluster in clusters:

        print(metric_name, fit, cluster)

        kmeans_file = (
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_{fit}"
            / f"kmeans_metric_{metric_name}_parcel_{parcel}_gs_{gs}_fit_{fit}.mat"
        )

        mat = sio.loadmat(kmeans_file)
        cluster_vals = mat[f"cluster_{cluster}"][0][0][-1]

        T = conn.shape[0]

        dfs = []

        for ii in range(T):

            vec = conn.iloc[ii, :].values

            for jj in range(cluster):

                PATT = cluster_vals[jj]

                value = cmetric.get_function()(vec, PATT)

                tmp_df = pd.DataFrame(
                    {
                        "subject": [df["sub"].iloc[ii]],
                        "run": [df["run"].iloc[ii]],
                        "centroid": "P" + str(jj),
                        f"{coupling_metric}": value,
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

        res = pd.concat(dfs)
        res = res.replace(
            {"ExAlert": "Alert", "ExSleepy": "Sleepy", "NORECALL": "MINDBLANK"}
        )

        (
            distances_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
        ).mkdir(exist_ok=True, parents=True)

        res.to_csv(
            distances_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"distances_kmetric_{metric_name}_cmetric_{coupling_metric}_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit-events_{fit}.csv",
            index=None,
        )
# %%
