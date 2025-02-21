#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import time
from argparse import ArgumentParser

import numpy as np
from scipy import io as sio
from scipy.stats import zscore
from mne.utils import set_log_file

from lib.constants import (
    ROI_DIR,
    CONN_DIR,
    TASK_TR,
    REST_TR,
)

from lib.logger import *
from lib.parallel import *
from lib.coherence import *

# %% Denoise start time
start = time.time()

## %% Create a parser

# parser = ArgumentParser(description="Run fMRI denoising")
# parser.add_argument("--subject", nargs=1, type=str, help="Subject ID to denoise")
# parser.add_argument("--run", nargs=1, type=str, help="fMRI run to denoise")
# parser.add_argument(
#     "--parcel",
#     nargs=1,
#     type=int,
#     choices=[100, 200, 400, 600, 1000],
#     help="Parcellation size to use",
# )
# parser.add_argument(
#     "--remove-gs",
#     nargs=1,
#     type=str2bool,
#     help="Regress global signal (GS + 3 expansion)",
# )
# parser.add_argument(
#     "--remove-task",
#     nargs=1,
#     type=str2bool,
#     help="Create a task regressor for SART task and include it in GLM",
# )


# args = parser.parse_args()

# subject = args.subject[0] if isinstance(args.subject, list) else args.subject
# run = args.run[0] if isinstance(args.run, list) else args.run
# parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
# remove_gs = args.remove_gs[0] if isinstance(args.remove_gs, list) else args.remove_gs
# remove_task = (
#     args.remove_task[0] if isinstance(args.remove_task, list) else args.remove_task
# )
# %%
subject = "sub-205"
run = 1
parcel = 100
remove_gs = False
remove_task = False

# %%
TR = REST_TR if run == "rest" else TASK_TR  # use task TR only for runs, not for rest
remove_first = 3  # remove the first three volumes
n_roi = parcel + 32  # the total ROI = Schaefer + Tian
remove_task = remove_task and (run != "rest")  # there are no tasks to remove in rest
task_name = "Rest" if run == "rest" else "gonogo"  # for template purposes

# %% define output format to save space earlier
if task_name == "Rest":
    fname_template = (
        f"{subject}_task-{task_name}_desc-regressGS-{remove_gs}_nROI-{n_roi}"
    )
else:
    fname_template = f"{subject}_task-{task_name}_run-0{run}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}"


# %% Create a logger
CONN_DIR.mkdir(parents=True, exist_ok=True)

log_out_name = CONN_DIR / f"{fname_template}-coherence.log"
set_log_file(log_out_name)
configure_logging()
log_versions()


# %%
logger.info(f"Starting denoising pipeline ...")
logger.info(f"Subject {subject}")
logger.info(f"Run {run}")
logger.info(f"Task {task_name}")
logger.info(f"TR {TR}")
logger.info(f"N Parcels {n_roi}")
logger.info(f"Remove global signal {remove_gs}")
logger.info(f"Remove task events {remove_task}")

# %%
roi_file = ROI_DIR / f"{subject}" / f"{fname_template}_ROI-timeseries.txt"
logger.info(f"Loading ROI timeseries from {roi_file} ...")
roi_sig = np.loadtxt(roi_file)
logger.info(f"Expected {n_roi} ROI, got {roi_sig.shape[0]} ROI")

# %%
logger.info(f"Z-scoring ROI timeseries ...")
zscore_sig = zscore(roi_sig, axis=1)
logger.info(f"Z-scoring finished")

# %%
logger.info(f"Bandpass filtering ROI timeseries [0.01 - 0.04] Hz ...")
sigc = np.concatenate(
    (np.fliplr(zscore_sig), zscore_sig, np.fliplr(zscore_sig)), axis=1
)
sigf = bp_filter(sigc, fmin=0.01, fmax=0.04, TR=TR, order=2)
bpf_sig = sigf[:, zscore_sig.shape[1] : zscore_sig.shape[1] * 2]
logger.info(f"Bandpass filtering finished")

# %%
logger.info(
    f"Applying Empirical Mode Decomposition and extracting first IMF at each ROI ..."
)
first_imf_sig = np.array([extract_first_imf(roi) for roi in bpf_sig])
first_imf_sig[np.isnan(first_imf_sig)] = 0
logger.info(f"Empirical Mode Decomposition finished")

# %%
logger.info(f"Estimating pairwise coherence ...")

# estimate hilbert angle
phi = np.angle(signal.hilbert(first_imf_sig, axis=1))
# preallocate size
idx = np.tril_indices(n_roi, k=-1)
n_volumes = first_imf_sig.shape[1]
n_connections = len(idx[0])
patterns = np.zeros((n_volumes, n_connections), dtype=np.float16)

for volume in range(n_volumes):

    # broadcast and extract differences in phases
    phase_diff = adif(phi[:, volume][:, None], phi[:, volume])
    # warp to cos space
    conn_mat = np.cos(phase_diff)
    # extract only upper triangular
    patterns[volume] = conn_mat[idx]

logger.info(f"Estimated pairwise coherence")

# %%
res = {}
res["conn"] = patterns
res["subject"] = subject
res["run"] = run
res["remove_gs"] = remove_gs
res["remove_task"] = remove_task
res["parcel"] = parcel

# %%
out_dir = CONN_DIR / subject
out_dir.mkdir(parents=True, exist_ok=True)
out_name = out_dir / f"{fname_template}_IPC.mat"
logger.info(f"Saving mat file at {out_name}...")
sio.savemat(out_name, mdict=res)
logger.info(f"Saving mat finished")
end = time.time()
logger.info(
    f" Finished FC coherence pipeline --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
remove_file_logging()

# %%
