# %%
import pandas as pd
import numpy as np
from pathlib import Path
import itertools

from tqdm import tqdm

from utils.gs import *

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
out_dir = bids_dir / "derivatives" / "analysis" / "global_signal"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

out_dir.mkdir(exist_ok=True, parents=True)
# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
atlas_list = [100]
lags = [0, 1, 2]

fit_events = True
gs_included = False
# %%
pbar = tqdm(total=len(subject_list) * len(atlas_list) * len(lags) * 4)

for lag in lags:
    for parcel in atlas_list:
        dfs = []
        for sub in subject_list:

            runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
            for run in runs:

                # grab lag and roi files
                lag_file = list(
                    lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
                )[0]
                roi_file = list(
                    (roi_dir / sub).glob(
                        f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                    )
                )[0]

                gs = np.genfromtxt(roi_file).mean(0)
                events = pd.read_csv(lag_file).values.reshape(-1)

                gs_df = pd.DataFrame({"gs": gs, "report": events})
                gs_df = gs_df.query("report != '-1'")

                res = gs_df.groupby("report").agg(
                    gs_abs=("gs", lambda x: np.abs(x).mean()),
                    gs_std=("gs", lambda x: np.std(x)),
                    gs_norm=("gs", lambda x: np.linalg.norm(x)),
                )

                res = res.reset_index()
                res["report"] = res["report"].str.split("_", expand=True)[0]
                res["subj_ID"] = sub
                res["run_ID"] = run
                dfs.append(res)

                pbar.update(1)
                pbar.set_description(
                    f"Subject {sub}, Run {run}, Parcel {parcel}, Lag {lag}"
                )

        df = pd.concat(dfs)
        df = df.replace({"report": {"NORECALL": "MINDBLANK"}})
        df.to_csv(
            out_dir / f"all_global_per_mental_lag_{lag}_parcel_{parcel}.csv", index=None
        )


# %%
pbar = tqdm(total=len(subject_list) * len(atlas_list) * len(lags) * 4)
for lag in lags:
    for parcel in atlas_list:

        dfs = []
        for sub in subject_list:

            runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
            for run in runs:

                # grab lag and roi files
                lag_file = list(
                    lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
                )[0]
                roi_file = list(
                    (roi_dir / sub).glob(
                        f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                    )
                )[0]

                gs = np.genfromtxt(roi_file).mean(0)
                events = pd.read_csv(lag_file).values.reshape(-1)

                gs_df = pd.DataFrame({"gs": gs, "report": events})
                gs_df = gs_df.query("report != '-1'")

                res = gs_df.groupby("report").agg(
                    gs_abs=("gs", lambda x: np.abs(x).mean()),
                    gs_std=("gs", lambda x: np.std(x)),
                    gs_norm=("gs", lambda x: np.linalg.norm(x)),
                )

                res = res.reset_index()
                res["report"] = res["report"].str.split("_", expand=True)[0]
                res["subj_ID"] = sub
                res["run_ID"] = run
                dfs.append(res)

                pbar.update(1)
                pbar.set_description(
                    f"Subject {sub}, Run {run}, Parcel {parcel}, Lag {lag}"
                )

        df = pd.concat(dfs)
        df = df.replace({"report": {"NORECALL": "MINDBLANK"}})
        df.to_csv(
            out_dir / f"all_global_per_alert_lag_{lag}_parcel_{parcel}.csv", index=None
        )


# %%
################## EXAMINE MENTAL STATE PER ROI ##################
for parcel in atlas_list:
    for lag in lags:
        dfs = []
        for sub in subject_list:

            runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
            for run in runs:

                # grab lag and roi files
                lag_file = list(
                    lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
                )[0]
                roi_file = list(
                    (roi_dir / sub).glob(
                        f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                    )
                )[0]

                gs = np.genfromtxt(roi_file)
                events = pd.read_csv(lag_file).values.reshape(-1)

                tmp = pd.DataFrame(np.c_[gs.T, events])
                dfs.append(tmp)

        true_parcel = parcel + 19
        df = pd.concat(dfs)
        df = df.loc[df[true_parcel] != "-1"]
        df = (
            df.groupby(true_parcel)
            .apply(apply_norm_to_columns, parcel=true_parcel)
            .reset_index()
        )
        df[["state", "sub", "run", "lag", "id"]] = df[true_parcel].str.split(
            "_", expand=True
        )

        df = df.replace({"state": {"NORECALL": "MINDBLANK"}})
        df.to_csv(out_dir / f"gs_mental_per_roi_parcel_{parcel}_lag_{lag}.csv")

# %%
for parcel in atlas_list:
    for lag in lags:
        dfs = []
        for sub in subject_list:

            runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
            for run in runs:

                # grab lag and roi files
                lag_file = list(
                    lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
                )[0]
                roi_file = list(
                    (roi_dir / sub).glob(
                        f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                    )
                )[0]

                gs = np.genfromtxt(roi_file)
                events = pd.read_csv(lag_file).values.reshape(-1)

                tmp = pd.DataFrame(np.c_[gs.T, events])
                dfs.append(tmp)

        true_parcel = parcel + 19
        df = pd.concat(dfs)
        df = df.loc[df[true_parcel] != "-1"]
        df = (
            df.groupby(true_parcel)
            .apply(apply_norm_to_columns, parcel=true_parcel)
            .reset_index()
        )
        df[["state", "sub", "run", "lag", "id"]] = df[true_parcel].str.split(
            "_", expand=True
        )

        df = df.replace(
            {"state": {"ExAlert": "Alert"}, "state": {"ExSleepy", "Sleepy"}}
        )

        df.to_csv(out_dir / f"gs_alert_per_roi_parcel_{parcel}_lag_{lag}.csv")


# %%
