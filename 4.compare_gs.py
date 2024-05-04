# %%
import pandas as pd
import numpy as np
from pathlib import Path
import itertools

from utils.gs import *

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
out_dir = bids_dir / "derivatives" / "analysis" / "global_signal"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

atlas_file = (
    atlas_dir
    / "tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz"
)
# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
lags = [0, 1, 2]

# %%
for lag in lags:
    dfs = []
    for sub in subject_list:

        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            # grab lag and roi files
            lag_file = list(
                lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
            )[0]
            roi_file = list((roi_dir / sub).glob(f"*run_{run}.txt"))[0]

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

    df = pd.concat(dfs)
    df = df.replace({"report": {"NORECALL": "MINDBLANK"}})
    df.to_csv(out_dir / f"all_global_per_mental_lag_{lag}.csv", index=None)


# %%
for lag in lags:
    dfs = []
    for sub in subject_list:

        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            # grab lag and roi files
            lag_file = list(
                lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
            )[0]
            roi_file = list((roi_dir / sub).glob(f"*run_{run}.txt"))[0]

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

    df = pd.concat(dfs)
    df = df.replace({"report": {"NORECALL": "MINDBLANK"}})
    df.to_csv(out_dir / f"all_global_per_alert_lag_{lag}.csv", index=None)

# %%
################## EXAMINE MENTAL STATE PER ROI ##################
for lag in lags:
    dfs = []
    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            # grab lag and roi files
            lag_file = list(
                lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
            )[0]
            roi_file = list((roi_dir / sub).glob(f"*run_{run}.txt"))[0]

            gs = np.genfromtxt(roi_file)
            events = pd.read_csv(lag_file).values.reshape(-1)

            tmp = pd.DataFrame(np.c_[gs.T, events])
            dfs.append(tmp)

    df = pd.concat(dfs)
    df = df.loc[df[100] != "-1"]
    df = df.groupby(100).apply(np.std).reset_index()

    df[100] = df[100].str.split("_", expand=True)[0]
    df = df.replace({100: {"NORECALL": "MINDBLANK"}})

    print(lag)
    print(df.loc[df[100] == "MINDBLANK"].iloc[:, 1:].mean(axis=None))
    print(df.loc[df[100] == "MINDWANDER"].iloc[:, 1:].mean(axis=None))
    print(df.loc[df[100] == "ONTASK"].iloc[:, 1:].mean(axis=None))

    for combination in itertools.combinations(["MINDBLANK", "MINDWANDER", "ONTASK"], 2):
        res_mat, diff_mat, t_mat = calculate_per_roi_gs(
            df, state1=combination[0], state2=combination[1]
        )
        save_gs_image(
            atlas=atlas_file,
            out_dir=out_dir,
            state1=combination[0],
            state2=combination[1],
            lag=lag,
            which="t",
            t_mat=t_mat,
        )

# %%
for lag in lags:
    dfs = []
    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            # grab lag and roi files
            lag_file = list(
                lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
            )[0]
            roi_file = list((roi_dir / sub).glob(f"*run_{run}.txt"))[0]

            gs = np.genfromtxt(roi_file)
            events = pd.read_csv(lag_file).values.reshape(-1)

            tmp = pd.DataFrame(np.c_[gs.T, events])
            dfs.append(tmp)

    df = pd.concat(dfs)
    df = df.loc[df[100] != "-1"]
    df = df.groupby(100).apply(np.std).reset_index()

    df[100] = df[100].str.split("_", expand=True)[0]
    df = df.replace({100: {"ExAlert": "Alert"}, 100: {"ExSleepy", "Sleepy"}})

    res_mat, diff_mat, t_mat = calculate_per_roi_gs(df, state1="Alert", state2="Sleepy")
    save_gs_image(
        atlas=atlas_file,
        out_dir=out_dir,
        state1="Alert",
        state2="Sleepy",
        lag=lag,
        which="t",
        t_mat=t_mat,
    )
