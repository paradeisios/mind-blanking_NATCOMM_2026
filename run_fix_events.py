# %%
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nb

from lib.constants import BIDS_DIR, ANALYSIS_DIR, TASK_TR

# %%
remove_first = 3  # remove the first three volumes
offset = remove_first * TASK_TR
duration_scans = int(10 / TASK_TR)

# %%
subject = "sub-205"
run = 1
lag = 0

# %%
events_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_events.tsv"
func_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_bold.nii.gz"
# %%
events_df = pd.read_csv(events_fname,sep="\t")
func_img = nb.load(func_fname)

# %%
scan_length = func_img.shape[-1] - remove_first

mental_array = np.repeat("task",scan_length).astype(object)
alert_array = np.repeat("task",scan_length).astype(object)

# %%
mental_events_df = events_df.query('trial_type in ["MINDWANDER", "MINDBLANK", "ONTASK", "NORECALL"]').copy()
mental_events_df["onset_sec"] = mental_events_df["onset"] - offset
mental_events_df["onset_scan"] = (mental_events_df["onset_sec"] / TASK_TR).astype(int)

for indx,row in mental_events_df.iterrows():
    # subtract by one because you start counting scans from 1, not 0
    start = row["onset_scan"] + lag - 1
    end = start + duration_scans
    mental_array[start:end] = "_".join([row["trial_type"],subject,f"run_{run}",f"lag_{lag}",f"indx_{indx}"])

# %%
alert_events_df = events_df.query('trial_type in ["ExAlert", "Alert", "Sleepy", "ExSleepy"]').copy()
alert_events_df["onset_sec"] = alert_events_df["onset"] - offset
alert_events_df["onset_scan"] = (alert_events_df["onset_sec"] / TASK_TR).astype(int)

for indx,row in alert_events_df.iterrows():
    # subtract by one because you start counting scans from 1, not 0
    start = row["onset_scan"] + lag - 1
    end = start + duration_scans
    alert_array[start:end] = "_".join([row["trial_type"],subject,f"run_{run}",f"lag_{lag}",f"indx_{indx}"])

# %%
lag_df = pd.DataFrame({"mental":mental_array,"alert":alert_array})
# %%
lag_out_dir = ANALYSIS_DIR / "lags" / f"{subject}"
lag_out_dir.mkdir(parents=True,exist_ok=True)

lag_out_name = lag_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-probe-{probe}_lag-{lag}_events.txt"

np.savetxt(lag_out_name, probe_array)