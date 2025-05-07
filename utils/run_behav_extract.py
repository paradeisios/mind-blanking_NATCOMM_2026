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

# %%
start = time.time()
TR = 1.56

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
raw_dir = Path("/data/project/mb_monash/raw/")
behav_dir  = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "behavioral"

# %%
event_files = list(raw_dir.glob("Timing2/*.csv"))

for file in event_files:

    subject = file.name.split("_")[1].replace("s","sub-")
    run = file.name.split("_")[-1].split(".")[0].replace('Block',"")
    
    print(subject,run)

    events_block_df = pd.read_csv(file)

    q1_probe = events_block_df.query(
        'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
    )
    q1_resp = events_block_df.query('Type.str.contains("Q1Resp")', engine="python")
    q3_resp = events_block_df.query('Type.str.contains("Q3Resp")', engine="python")

    onset = q1_probe["Onset"].values
    response = q1_resp["Onset"].values
    mental_state = q1_probe["Type"].str.replace("Q1", "").values
    alert_state = q3_resp["Type"].str.replace("Q3Resp", "").values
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

    if subject == "sub-207" and run == "22":
        alert_state = alert_state[1:]


    rt_df = pd.DataFrame(
        {"onset": onset, "response": response, "mental": mental_state, "alert": alert_state}
    )
    rt_df["rt"] = rt_df["response"] - rt_df["onset"]
    rt_df = rt_df.assign(subj_id=subject, run_id=run)

    behav_out_dir = behav_dir / f"{subject}" / "dataframes"
    behav_out_dir.mkdir(parents=True, exist_ok=True)
    behav_out_name = (
        behav_out_dir / f"{subject}_task-gonogo_run-0{run}_desc-behavioral_events.tsv"
    )

    rt_df.to_csv(behav_out_name, sep="\t", index=None)
# %%
