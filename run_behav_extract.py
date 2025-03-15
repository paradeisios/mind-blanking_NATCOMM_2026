#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-28
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import time
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import nibabel as nb
from mne.utils import set_log_file

from lib.constants import BIDS_DIR, BEHAV_DIR, TASK_TR, RAW_DIR
from lib.logger import *

# %%
start = time.time()

# %% Some config information
remove_first = 3  # remove the first three volumes
offset = remove_first * TASK_TR
duration_scans = int(10 / TASK_TR)

# %%
parser = ArgumentParser(
    description="Create dataframes for behavioral analysis and lags"
)
parser.add_argument("--subject", nargs=1, type=str, help="Subject ID to denoise")
parser.add_argument("--run", nargs=1, type=str, help="fMRI run to denoise")
parser.add_argument(
    "--lag", nargs=1, type=int, help="How long to allow BOLD response to lag"
)

args = parser.parse_args()
subject = args.subject[0] if isinstance(args.subject, list) else args.subject
run = args.run[0] if isinstance(args.run, list) else args.run
lag = args.lag[0] if isinstance(args.lag, list) else args.lag

# Validate argument combinations
if run == "rest":
    parser.error("Invalid option.")

# %%
fname_template = f"{subject}_task-gonogo_run-0{run}"

BEHAV_DIR.mkdir(parents=True, exist_ok=True)
log_out_name = BEHAV_DIR / f"{fname_template}-behavioral.log"

set_log_file(log_out_name, overwrite=False)
configure_logging()
log_versions()

# %%
logger.info(f"Starting behavioral pipeline ...")
logger.info(f"Subject {subject}")
logger.info(f"Run {run}")
logger.info(f"Lag {lag}")

# %%
events_fname = (
    BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_events.tsv"
)
func_fname = (
    BIDS_DIR / f"{subject}" / "func" / f"{subject}_task-gonogo_run-0{run}_bold.nii.gz"
)
# %%
logger.info(f"Loading events from {events_fname}")
logger.info(f"Loading func image from {func_fname}")

events_df = pd.read_csv(events_fname, sep="\t")
func_img = nb.load(func_fname)

########################################################################################################################
########################################################################################################################
########################################################################################################################
# %%
logger.info(f"Original scan length {func_img.shape[-1]}")
scan_length = func_img.shape[-1] - remove_first
logger.info(f"Post removal scan length {scan_length}")

mental_array = np.repeat("task", scan_length).astype(object)
alert_array = np.repeat("task", scan_length).astype(object)

# %%
logger.info(f"Creating mental state array ...")

mental_events_df = events_df.query(
    'trial_type in ["MINDWANDER", "MINDBLANK", "ONTASK", "NORECALL"]'
).copy()
mental_events_df["onset_sec"] = mental_events_df["onset"] - offset
mental_events_df["onset_scan"] = (mental_events_df["onset_sec"] / TASK_TR).astype(int)

for indx, row in mental_events_df.iterrows():
    # subtract by one because you start counting scans from 1, not 0
    start = row["onset_scan"] + lag - 1
    if start < 0:
        continue
    end = start + duration_scans
    logger.info(f"Scan window: {[start,end]}")
    mental_array[start:end] = "_".join(
        [row["trial_type"], subject, f"run_{run}", f"lag_{lag}", f"indx_{indx}"]
    )

logger.info(f"Total mental state probes = {len(np.unique(mental_array)) - 1}")

if not (len(mental_array[mental_array != "task"]) / 6).is_integer():
    logger.warning(
        f"For the mental states, some probes do not have 6 scans preceding them"
    )

# %%
logger.info(f"Creating alert state array ...")

alert_events_df = events_df.query(
    'trial_type in ["ExAlert", "Alert", "Sleepy", "ExSleepy"]'
).copy()
alert_events_df["onset_sec"] = alert_events_df["onset"] - offset
alert_events_df["onset_scan"] = (alert_events_df["onset_sec"] / TASK_TR).astype(int)

for indx, row in alert_events_df.iterrows():
    # subtract by one because you start counting scans from 1, not 0
    start = row["onset_scan"] + lag - 1
    if start < 0:
        continue
    end = start + duration_scans
    logger.info(f"Scan window: {[start,end]}")
    end = start + duration_scans
    alert_array[start:end] = "_".join(
        [row["trial_type"], subject, f"run_{run}", f"lag_{lag}", f"indx_{indx}"]
    )

logger.info(f"Total alert state probes = {len(np.unique(alert_array)) - 1}")
# %%
lag_df = pd.DataFrame({"mental": mental_array, "alert": alert_array})
lag_df = lag_df.assign(subj_id=subject, run_id=run)

total_probes = lag_df.query("mental != 'task' and alert != 'task'").shape[0] / 6

logger.info(f"Total combined probes = {total_probes}")
if total_probes != 10:
    logger.warning(f"There are missing probes")

# %%
lag_out_dir = BEHAV_DIR / f"{subject}" / "lags"
lag_out_dir.mkdir(parents=True, exist_ok=True)
lag_out_name = lag_out_dir / f"{fname_template}_desc-lag-{lag}_events.tsv"

lag_df.to_csv(lag_out_name, sep="\t", index=None)
logger.info(f"Saved lag dataframe at {lag_out_dir}")
########################################################################################################################
########################################################################################################################
########################################################################################################################

# %%
logger.info("Starting reaction time dataframe ...")
subject_id = subject.split("-")[-1]
events_block_fname = RAW_DIR / "Timing2" / f"fulldesignmat_s{subject_id}_Block{run}.csv"

logger.info(f"Loading dataframe from {events_block_fname}")

# %%
events_block_df = pd.read_csv(events_block_fname)
# %%
logger.info(f"Extracting probe and response times ...")

q1_probe = events_block_df.query(
    'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
)
q1_resp = events_block_df.query('Type.str.contains("Q1Resp")', engine="python")
q3_resp = events_block_df.query('Type.str.contains("Q3Resp")', engine="python")

onset = q1_probe["Onset"].values
response = q1_resp["Onset"].values
mental_state = q1_probe["Type"].str.replace("Q1", "").values
alert_state = q3_resp["Type"].str.replace("Q3Resp", "").values
# %%
# subject specific fixes

# subject sub-208 had a big run (run=1) and a smaller run (run=2), where run=2 had only one probe
# so i need to remove the first of the two alert states as being carried over from other run
if subject == "sub-208" and run == "2":
    alert_state = alert_state[1:]
    response = response[1:]

# subject sub-218 had one very big run and then a smaller one. run=1 was interrupted mid report
# so the final report is inconclusive

if subject == "sub-218" and run == "1":
    onset = onset[:-1]
    mental_state = mental_state[:-1]

if subject == "sub-207" and run == "2":
    onset = onset[:-1]
    response = response[:-1]
    mental_state = mental_state[:-1]

# %%
logger.info(f"Creating reaction time dataframe ...")

rt_df = pd.DataFrame(
    {"onset": onset, "response": response, "mental": mental_state, "alert": alert_state}
)
rt_df["rt"] = rt_df["response"] - rt_df["onset"]
rt_df = rt_df.assign(subj_id=subject, run_id=run)

# %%
logger.info(f"Reaction frame dataframe shape = {rt_df.shape}")

valid_shape = rt_df.query("rt > 0").shape[0]

if valid_shape != total_probes:
    logger.error(
        "MAJOR ISSUE - CHECK WHY SOME PROBES DO NOT MUCH THE REACTION TIME DATA"
    )

# %%
behav_out_dir = BEHAV_DIR / f"{subject}" / "dataframes"
behav_out_dir.mkdir(parents=True, exist_ok=True)
behav_out_name = (
    behav_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-behavioral_events.tsv"
)

rt_df.to_csv(behav_out_name, sep="\t", index=None)
# %%
