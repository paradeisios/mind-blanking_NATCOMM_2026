# %%
import pandas as pd
import numpy as np
import nibabel as nb
from pathlib import Path

from scipy.stats import ttest_ind
from statsmodels.stats.multitest import fdrcorrection

from utils.gs import *

# %%
conf_dir = Path("/data/project/mb_monash/bids/derivatives/roi")
event_dir = Path("/data/project/mb_monash/bids/")
out_dir = Path("/data/project/mb_monash/bids/derivatives/analysis/global_signal")
atlas = (
    event_dir
    / "derivatives"
    / "atlas"
    / "schaefer_2018"
    / "tpl-MNI152NLin2009cAsym_res-01_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz"
)
lags = [0, 1, 2, 3]
TR = 1.56

lag = 1

# %%
subject_list = [x.name for x in conf_dir.glob("*") if x.name.startswith("sub")]

TR = 1.56
# %%
dfs = []

for sub in subject_list:
    for run in range(1, 5):

        if sub == "sub-207" and run == 2:
            continue

        conf_file = list((conf_dir / sub).glob(f"*run*{run}*txt"))[0]
        event_file = list((event_dir / sub / "func").glob(f"*_run-0{run}_events.tsv"))[
            0
        ]

        gs = np.genfromtxt(conf_file).mean(0)
        events = pd.read_csv(event_file, sep="\t")
        events = events.query(
            "Type.str.contains('State') and not Type.str.contains('Q3')"
        )

        events["Onset"] = np.floor((events["Onset"] / TR)).astype(int)
        events["Duration"] = np.floor((events["Duration"] / TR)).astype(int)

        event_array = np.repeat("-1", gs.shape).astype(object)

        for ii, row in events.iterrows():
            onset = row["Onset"] + lag
            event_array[onset : onset + 4] = row["Type"].split("_")[0] + f"_{ii}"

        gs_df = pd.DataFrame({"gs": gs, "ev": event_array})
        gs_df = gs_df.query("ev != '-1'")

        print(gs_df)

        res = gs_df.groupby("ev").agg(
            amp=("gs", lambda x: np.abs(x).mean()), std=("gs", lambda x: np.std(x))
        )
        res = res.reset_index()

        res["ev"] = res["ev"].str.split("_", expand=True)[0]

        res["sub"] = sub
        res["run"] = run
        dfs.append(res)

df = pd.concat(dfs)
df = df.replace({"ev": {"NORECALL": "MINDBLANK"}})
df.to_csv(out_dir / "all_global_per_state.csv", index=None)

# %%
dfs = []
for sub in subject_list:
    for run in range(1, 5):

        if sub == "sub-207" and run == 2:
            continue

        conf_file = list((conf_dir / sub).glob(f"*run*{run}*txt"))[0]
        event_file = list((event_dir / sub / "func").glob(f"*_run-0{run}_events.tsv"))[
            0
        ]
        gs = np.genfromtxt(conf_file)
        events = pd.read_csv(event_file, sep="\t")
        events = events.query(
            "Type.str.contains('State') and not Type.str.contains('Q3')"
        )

        events["Onset"] = np.floor((events["Onset"] / TR)).astype(int)
        events["Duration"] = np.floor((events["Duration"] / TR)).astype(int)

        event_array = np.repeat("-1", gs.shape[1]).astype(object)

        for ii, row in events.iterrows():
            onset = row["Onset"] + lag
            event_array[onset : onset + 4] = row["Type"].split("_")[0] + f"_{ii}"

        tmp = pd.DataFrame(np.c_[gs.T, event_array])
        dfs.append(tmp)

# %%
df = pd.concat(dfs)
df = df.loc[df[100] != "-1"]
df = df.groupby(100).apply(np.std).reset_index()
df[100] = df[100].str.split("_", expand=True)[0]
df = df.replace({100: {"NORECALL": "MINDBLANK"}})

res_mat, diff_mat, t_mat = calculate_per_roi_gs(
    df, state1="MINDBLANK", state2="MINDWANDER"
)
save_gs_image(
    atlas,
    out_dir,
    state1="MINDBLANK",
    state2="MINDWANDER",
    which="t",
    t_mat=t_mat,
    lag=1,
)

res_mat, diff_mat, t_mat = calculate_per_roi_gs(df, state1="MINDBLANK", state2="ONTASK")
save_gs_image(
    atlas, out_dir, state1="MINDBLANK", state2="ONTASK", which="t", t_mat=t_mat
)

res_mat, diff_mat, t_mat = calculate_per_roi_gs(
    df, state1="MINDWANDER", state2="ONTASK"
)
save_gs_image(
    atlas, out_dir, state1="MINDWANDER", state2="ONTASK", which="t", t_mat=t_mat
)


# %%
dfs = []

for sub in subject_list:
    for run in range(1, 5):

        if sub == "sub-207" and run == 2:
            continue

        conf_file = list((conf_dir / sub).glob(f"*run*{run}*txt"))[0]
        event_file = list((event_dir / sub / "func").glob(f"*_run-0{run}_events.tsv"))[
            0
        ]

        gs = np.genfromtxt(conf_file).mean(0)
        events = pd.read_csv(event_file, sep="\t")
        events = events.query(
            "Type.str.contains('Q3') and not Type.str.contains('Resp')"
        )

        events["Onset"] = np.floor((events["Onset"] / TR)).astype(int)
        events["Duration"] = np.floor((events["Duration"] / TR)).astype(int)

        event_array = np.repeat("-1", gs.shape).astype(object)

        for ii, row in events.iterrows():
            onset = row["Onset"] + lag
            event_array[onset : onset + 4] = row["Type"].split("_")[0] + f"_{ii}"

        gs_df = pd.DataFrame({"gs": gs, "alert": event_array})
        gs_df = gs_df.query("alert != '-1'")

        print(gs_df)

        res = gs_df.groupby("alert").agg(
            amp=("gs", lambda x: np.abs(x).mean()), std=("gs", lambda x: np.std(x))
        )
        res = res.reset_index()

        res["alert"] = res["alert"].str.split("_", expand=True)[0].replace("Q3", "")

        res["sub"] = sub
        res["run"] = run
        dfs.append(res)

df = pd.concat(dfs)
df.to_csv(out_dir / "all_global_per_alert.csv", index=None)
# %%
dfs = []
for sub in subject_list:
    for run in range(1, 5):

        if sub == "sub-207" and run == 2:
            continue

        conf_file = list((conf_dir / sub).glob(f"*run*{run}*txt"))[0]
        event_file = list((event_dir / sub / "func").glob(f"*_run-0{run}_events.tsv"))[
            0
        ]
        gs = np.genfromtxt(conf_file)
        events = pd.read_csv(event_file, sep="\t")
        events = events.query(
            "Type.str.contains('Q3') and not Type.str.contains('Resp')"
        )

        events["Onset"] = np.floor((events["Onset"] / TR)).astype(int)
        events["Duration"] = np.floor((events["Duration"] / TR)).astype(int)

        event_array = np.repeat("-1", gs.shape[1]).astype(object)

        for ii, row in events.iterrows():
            onset = row["Onset"] + lag
            event_array[onset : onset + 4] = row["Type"].split("_")[0] + f"_{ii}"

        tmp = pd.DataFrame(np.c_[gs.T, event_array])
        dfs.append(tmp)
# %%
df = pd.concat(dfs)
df = df.loc[df[100] != "-1"]
df = df.groupby(100).apply(np.std).reset_index()
df[100] = df[100].str.split("_", expand=True)[0]
df[100] = df[100].str.replace("Q3", "")


res_mat, diff_mat, t_mat = calculate_per_roi_gs(
    df, state1="MINDBLANK", state2="MINDWANDER"
)
save_gs_image(
    atlas, out_dir, state1="MINDBLANK", state2="MINDWANDER", which="t", t_mat=t_mat
)

res_mat, diff_mat, t_mat = calculate_per_roi_gs(df, state1="MINDBLANK", state2="ONTASK")
save_gs_image(
    atlas, out_dir, state1="MINDBLANK", state2="ONTASK", which="t", t_mat=t_mat
)

res_mat, diff_mat, t_mat = calculate_per_roi_gs(
    df, state1="MINDWANDER", state2="ONTASK"
)
save_gs_image(
    atlas, out_dir, state1="MINDWANDER", state2="ONTASK", which="t", t_mat=t_mat
)
