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
probe = "mental"

# %%
events_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_events.tsv"
func_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_bold.nii.gz"
# %%
events_df = pd.read_csv(events_fname,sep="\t")
func_img = nb.load(func_fname)

# %%
scan_length = func_img.shape[-1] - remove_first
probe_array = np.repeat("task",scan_length).astype(object)
# %%

if probe == "mental":
    probe_events_df = events_df.query('trial_type in ["MINDWANDER", "MINDBLANK", "ONTASK", "NORECALL"]').copy()

else:
    probe_events_df = events_df.query('trial_type in ["ExAlert", "Alert", "Sleepy", "ExSleepy"]').copy()

probe_events_df["onset_sec"] = probe_events_df["onset"] - offset
probe_events_df["onset_scan"] = (probe_events_df["onset_sec"] / TASK_TR).astype(int)

for indx,row in probe_events_df.iterrows():
    # subtract by one because you start counting scans from 1, not 0
    start = row["onset_scan"] + lag - 1
    end = start + duration_scans
    probe_array[start:end] = row["trial_type"]

# %%
lag_out_dir = ANALYSIS_DIR / "lags" / f"{subject}"
lag_out_dir.mkdir(parents=True,exist_ok=True)

lag_out_name = lag_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-probe-{probe}_lag-{lag}_events.txt"

np.savetxt(lag_out_name, probe_array)