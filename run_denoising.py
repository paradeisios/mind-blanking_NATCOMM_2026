#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import shutil
import time
from argparse import ArgumentParser

import numpy as np
from nipype.interfaces.fsl import ApplyMask, GLM, ExtractROI
from mne.utils import set_log_file

from lib.constants import (
    DERIVATIVES_DIR,
    FMRIPREP_DIR,
    SCHAEFER_EXT_DIR,
    DENOISE_DIR,
    ROI_DIR,
    TASK_TR,
    REST_TR,
)
from lib.denoise import (
    create_design_matrix,
    bandpass_filter,
    roi_t_extract,
)
from lib.logger import *
from lib.parallel import *

# %% Denoise start time
start = time.time()

# %% Create a parser

parser = ArgumentParser(description="Run fMRI denoising")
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

args = parser.parse_args()

subject = args.subject[0] if isinstance(args.subject, list) else args.subject
run = args.run[0] if isinstance(args.run, list) else args.run
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
remove_gs = args.remove_gs[0] if isinstance(args.remove_gs, list) else args.remove_gs
remove_task = (
    args.remove_task[0] if isinstance(args.remove_task, list) else args.remove_task
)
# %%
TR = REST_TR if run == "rest" else TASK_TR  # use task TR only for runs, not for rest
remove_first = 3  # remove the first three volumes
n_roi = parcel + 32  # the total ROI = Schaefer + Tian
remove_task = remove_task and (run != "rest")  # there are no tasks to remove in rest
task_name = "Rest" if run == "rest" else "gonogo"  # for template purposes

# %% define output format to save space earlier
if task_name == "Rest":
    fname_template = f"{subject}_task-{task_name}"
    out_name_template = fname_template + f"_desc-regressGS-{remove_gs}_nROI-{n_roi}"

else:
    fname_template = f"{subject}_task-{task_name}_run-0{run}"
    out_name_template = (
        fname_template
        + f"_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}"
    )

# %% Create a logger
DENOISE_DIR.mkdir(parents=True, exist_ok=True)

log_out_name = DENOISE_DIR / f"{out_name_template}-denoise.log"
set_log_file(log_out_name)
configure_logging(project="MONASH")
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
tmp_dir = (
    DENOISE_DIR
    / "tmp"
    / f"{subject}"
    / f"run_{run}"
    / f"regress_gs_{remove_gs}"
    / f"remove_task_{remove_task}"
    / f"parcel_{parcel}"
)
tmp_dir.mkdir(parents=True, exist_ok=True)
logger.info(f"Created temporary folder at {tmp_dir}")

# %% Data Loading
func_img = (
    FMRIPREP_DIR
    / subject
    / "func"
    / f"{fname_template}_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
)
mask_img = (
    FMRIPREP_DIR
    / subject
    / "func"
    / f"{fname_template}_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz"
)
confounds_file = (
    FMRIPREP_DIR / subject / "func" / f"{fname_template}_desc-confounds_timeseries.tsv"
)
atlas_img = (
    SCHAEFER_EXT_DIR
    / "MNIvolumetric"
    / f"Schaefer2018_{parcel}Parcels_7Networks_order_Tian_Subcortex_S2_3T_MNI152NLin2009cAsym_2mm.nii.gz"
)

if remove_task:
    events_file = DERIVATIVES_DIR / "events" / subject / f"{fname_template}_events.tsv"
else:
    events_file = None

assert func_img.exists()
logger.info(f"Loading func image from {func_img}")
assert mask_img.exists()
logger.info(f"Loading mask image from {mask_img}")
assert confounds_file.exists()
logger.info(f"Loading conf file  from {confounds_file}")
assert atlas_img.exists()
logger.info(f"Loading atlas image from {atlas_img}")

if remove_task:
    assert events_file.exists()
    logger.info(f"Loading events file from {events_file}")

# %% Design matrix
logger.info(f"Creating design matrix ...")

if remove_gs:
    logger.info(f"Including global signal and 3 expansion parameters")

if remove_task:
    logger.info(f"Including task regressors for SART task")

desmat_df, desmat_out_name = create_design_matrix(
    fname_template=fname_template,
    confounds_file=confounds_file,
    denoise_dir=DENOISE_DIR,
    TR=TR,
    remove_gs=remove_gs,
    remove_task=remove_task,
    remove_first=remove_first,
    events_file=events_file,
)

logger.info(f"Saved design matrix: Size = {desmat_df.shape}")
# %% Extract first volumes
logger.info(f"Removing the first {remove_first} BOLD volumes ...")

extracter = ExtractROI()
extracter.inputs.in_file = func_img
extracter.inputs.roi_file = str(
    tmp_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_removed-{remove_first}-scans_bold.nii.gz"
)
extracter.inputs.t_min = remove_first
extracter.inputs.t_size = -1
extracted = extracter.run().outputs

logger.info(f"Saved extracted BOLD image at {extracted.roi_file}")

# %% Mask functional images
logger.info(f"Masking functional image ...")

masker = ApplyMask()
masker.inputs.in_file = extracted.roi_file
masker.inputs.out_file = str(
    tmp_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_desc-masked_bold.nii.gz"
)
masker.inputs.mask_file = mask_img
masked = masker.run().outputs

logger.info(f"Saved masked image at {masked.out_file}")

# %% Remove confounds using GLM
logger.info(f"Regressing out confounds ...")

glm = GLM()
glm.inputs.in_file = masked.out_file
glm.inputs.out_file = str(
    tmp_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_glm.nii.gz"
)
glm.inputs.out_res_name = str(
    tmp_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_glm-residuals.nii.gz"
)
glm.inputs.design = desmat_out_name
residuals = glm.run().outputs

logger.info(f"Saved GLM residuals at {residuals.out_res}")

# %% Bandpass filter
logger.info(f"Bandpass filtering {residuals.out_res}...")

residuals_out_name = (
    tmp_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_glm-residuals-bpf.nii.gz"
)

bpf_residuals = bandpass_filter(
    signal=residuals.out_res, lowpass_freq=0.09, highpass_freq=0.008, TR=TR
)
bpf_residuals.to_filename(residuals_out_name)
logger.info(f"Saved band-passed GLM residuals at {residuals_out_name}")

# %% Extract ROI
logger.info(f"Extracting ROI timeseries from {residuals_out_name}...")

roi_signal = roi_t_extract(bpf_residuals, atlas_img)

out_dir = ROI_DIR / f"{subject}"
out_dir.mkdir(parents=True, exist_ok=True)
roi_out_name = (
    out_dir
    / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_ROI-timeseries.txt"
)
np.savetxt(roi_out_name, roi_signal)
logger.info(f"Saved ROI timeseries from {roi_out_name}")


# %% Delete temporary folder
# logger.info(f"Deleting temporary folder {tmp_dir} ...")
# shutil.rmtree(tmp_dir, ignore_errors=False, onerror=None)
# logger.info(f"Deleted temporary folder {tmp_dir}")

# %% Denoise end time
end = time.time()
logger.info(
    f"Finished denoising pipeline  --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
# %%
