#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-03-13
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import time
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy import signal
from mne.utils import set_log_file

from lib.constants import ROI_DIR, BEHAV_DIR, GS_DIR

from lib.logger import *
from lib.parallel import *

# %% Denoise start time
start = time.time()

# %% Create a parser

parser = ArgumentParser(description="Run global signal extraction")
parser.add_argument("--subject", nargs=1, type=str, help="Subject ID to denoise")
parser.add_argument("--run", nargs=1, type=str, help="fMRI run to denoise")
parser.add_argument(
    "--parcel",
    nargs=1,
    type=int,
    choices=[100, 200, 400, 600, 1000],
    help="Parcellation size to use",
)
parser.add_argument(
    "--remove-gs",
    nargs=1,
    type=str2bool,
    help="Regress global signal (GS + 3 expansion)",
)
parser.add_argument(
    "--remove-task",
    nargs=1,
    type=str2bool,
    help="Create a task regressor for SART task and include it in GLM",
)
parser.add_argument(
    "--lag",
    nargs=1,
    type=int,
    help="How much to allow BOLD to lag",
    choices=[0, 1, 2, 3],
)


args = parser.parse_args()

subject = args.subject[0] if isinstance(args.subject, list) else args.subject
run = args.run[0] if isinstance(args.run, list) else args.run
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
remove_gs = args.remove_gs[0] if isinstance(args.remove_gs, list) else args.remove_gs
remove_task = (
    args.remove_task[0] if isinstance(args.remove_task, list) else args.remove_task
)
lag = args.lag[0] if isinstance(args.lag, list) else args.lag

# Validate argument combinations
if run == "rest":
    parser.error("The option '--run' is 'rest'. Invalid for present analysis")

# %%
n_roi = parcel + 32  # the total ROI = Schaefer + Tian
# %% define output format to save space earlier

fname_template = f"{subject}_task-gonogo_run-0{run}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_lag-{lag}"

# %% Create a logger
GS_DIR.mkdir(parents=True, exist_ok=True)

log_out_name = GS_DIR / f"{fname_template}-gs.log"
set_log_file(log_out_name, overwrite=False)
configure_logging()
log_versions()

# %%
logger.info(f"Starting global signal amplitude extraction pipeline ...")
logger.info(f"Subject {subject}")
logger.info(f"Run {run}")
logger.info(f"Task gonogo - Useless to extract from rest")
logger.info(f"N Parcels {n_roi}")
logger.info(f"Remove global signal {remove_gs}")
logger.info(f"Remove task events {remove_task}")

# %%
roi_file = (
    ROI_DIR
    / f"{subject}"
    / f"{subject}_task-gonogo_run-0{run}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_ROI-timeseries.txt"
)
logger.info(f"Loading ROI timeseries from {roi_file} ...")
roi_sig = np.loadtxt(roi_file).T
logger.info(f"Expected {n_roi} ROI, got {roi_sig.shape[1]} ROI")

# %%
lag_file = (
    BEHAV_DIR
    / f"{subject}"
    / "lags"
    / f"{subject}_task-gonogo_run-0{run}_desc-lag-{lag}_events.tsv"
)
logger.info(f"Loading lag file from {lag_file} ...")
lag_df = pd.read_csv(lag_file, sep="\t")

logger.info(f"Lag file size = {lag_df.shape} ...")

assert lag_df.shape[0] == roi_sig.shape[0]
# # %% Estimate global signal
# lag_df["global_signal"] = np.mean(roi_sig, axis=1)
# lag_df["global_signal_hilbert"] = np.abs(signal.hilbert(lag_df["global_signal"].values))

# # %% Generate using hilbert
# lag_df_nontask = lag_df.query('mental != "task" and alert != "task"')

# logger.info(f"Creating dataframe ...")

# tmp_dfs = []
# for indx, report_df in lag_df_nontask.groupby("mental"):

#     tmp_df = pd.DataFrame([{"subj_id" : report_df["subj_id"].values[0],
#                             "run_id" : report_df["run_id"].values[0],
#                             "mental" : report_df["mental"].values[0].split('_')[0],
#                             "alert": report_df["alert"].values[0].split('_')[0],
#                             "global_signal" : report_df["global_signal"].mean(),
#                             "global_signal_hilbert": report_df["global_signal_hilbert"].mean(),
#                             "global_signal_deviation": np.std(report_df["global_signal"]),
#                             "global_signal_euclidean": np.linalg.norm(report_df["global_signal"]),
#                             }])
#     tmp_dfs.append(tmp_df)

# # %%
# gs_df = pd.concat(tmp_dfs)

# # %%
# out_dir = GS_DIR / subject
# out_dir.mkdir(parents=True, exist_ok=True)
# out_name = out_dir / f"{fname_template}_global-signal-amplitude.tsv"
# logger.info(f"Saving tsv file at {out_name}...")

# gs_df.to_csv(out_name,sep="\t",index=None)

# logger.info(f"Saving tsv finished")
# end = time.time()
# logger.info(
#     f" Finished global signal amplitude pipeline --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
# )
# remove_file_logging()
# %%
# %% Estimate global signal
lag_df["global_signal"] = np.mean(roi_sig, axis=1)
lag_df["global_signal_hilbert"] = np.abs(signal.hilbert(lag_df["global_signal"].values))

# %% Generate using hilbert
gs_df = lag_df.query('mental != "task" and alert != "task"').copy()
gs_df["mental"] = gs_df["mental"].str.split("_", expand=True)[0]
gs_df["alert"] = gs_df["alert"].str.split("_", expand=True)[0]

# %%
# %%
out_dir = GS_DIR / subject
out_dir.mkdir(parents=True, exist_ok=True)
out_name = out_dir / f"{fname_template}_global-signal-amplitude.tsv"
logger.info(f"Saving tsv file at {out_name}...")

gs_df.to_csv(out_name, sep="\t", index=None)

logger.info(f"Saving tsv finished")
end = time.time()
logger.info(
    f" Finished global signal amplitude pipeline --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
remove_file_logging()
