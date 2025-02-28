#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-28
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import nibabel as nb

from lib.constants import BIDS_DIR, ANALYSIS_DIR, TASK_TR, RAW_DIR

# %%
remove_first = 3  # remove the first three volumes
offset = remove_first * TASK_TR
duration_scans = int(10 / TASK_TR)

# %%
parser = ArgumentParser(description="Create dataframes for behavioral analysis and lags")
parser.add_argument("--subject", nargs=1, type=str, help="Subject ID to denoise")
parser.add_argument("--run", nargs=1, type=str, help="fMRI run to denoise")
parser.add_argument("--lag", nargs=1, type=int, help="How long to allow BOLD response to lag")

args = parser.parse_args()
subject = args.subject[0] if isinstance(args.subject, list) else args.subject
run = args.run[0] if isinstance(args.run, list) else args.run
lag = args.lag[0] if isinstance(args.lag, list) else args.lag

# Validate argument combinations
if run == "rest":
    parser.error("Invalid option.")

# %%
events_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_events.tsv"
func_fname = BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_bold.nii.gz"
# %%
events_df = pd.read_csv(events_fname,sep="\t")
func_img = nb.load(func_fname)

########################################################################################################################
########################################################################################################################
########################################################################################################################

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
lag_df = lag_df.assign(subj_id = subject,
             run_id = run)
# %%
lag_out_dir = ANALYSIS_DIR / "lags" / f"{subject}"
lag_out_dir.mkdir(parents=True,exist_ok=True)
lag_out_name = lag_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-lag-{lag}_events.tsv"

lag_df.to_csv(lag_out_name,sep="\t",index=None)

########################################################################################################################
########################################################################################################################
########################################################################################################################

# %%
subject_id = subject.split("-")[-1]

# %%
events_block_fname = RAW_DIR / "Timing2" / f"fulldesignmat_s{subject_id}_Block{run}.csv"

# %%
events_block_df = pd.read_csv(events_block_fname)
# %%
q1_probe = events_block_df.query(
    'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
)
q1_resp = events_block_df.query('Type.str.contains("Q1Resp")', engine="python")
q3_resp = events_block_df.query('Type.str.contains("Q3Resp")', engine="python")

onset = q1_probe["Onset"].values
response = q1_resp["Onset"].values
mental_state = q1_probe["Type"].str.replace("Q1","").values
alert_state = q3_resp["Type"].str.replace("Q3Resp","").values

# %%
rt_df = pd.DataFrame({"onset":onset,"response":response,"mental":mental_state,"alert":alert_state})
rt_df["rt"] = rt_df["response"] - rt_df["onset"]
rt_df = rt_df.assign(subj_id = subject,
             run_id = run)
# %%
behav_out_dir = ANALYSIS_DIR / "behav" / "dataframes" / f"{subject}"
behav_out_dir.mkdir(parents=True,exist_ok=True)
behav_out_name = behav_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-behavioral_events.tsv"

rt_df.to_csv(behav_out_name,sep="\t",index=None)
# %%
