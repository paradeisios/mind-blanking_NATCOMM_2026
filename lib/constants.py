#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging


from pathlib import Path

# %%
SRC_DIR = Path("/data/project/mb_monash/")

RAW_DIR = SRC_DIR / "raw"
BIDS_DIR = SRC_DIR / "bids"
ATLAS_DIR = SRC_DIR / "atlas"

DERIVATIVES_DIR = BIDS_DIR / "derivatives"
SCHAEFER_EXT_DIR = (
    ATLAS_DIR
    / "schaefer_tian"
    / "subcortex"
    / "Group-Parcellation"
    / "3T"
    / "Cortex-Subcortex"
)

FMRIPREP_DIR = DERIVATIVES_DIR / "fmriprep"
DENOISE_DIR = DERIVATIVES_DIR / "denoise"
ANALYSIS_DIR = DERIVATIVES_DIR / "analysis"

ROI_DIR = ANALYSIS_DIR / "ROI_timeseries"
CONN_DIR = ANALYSIS_DIR / "coherence_mats"
KMEANS_DIR = ANALYSIS_DIR / "kmeans"

# %%
REST_TR = 0.91
TASK_TR = 1.56
