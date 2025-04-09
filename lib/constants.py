#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-19
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging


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
BEHAV_DIR = ANALYSIS_DIR / "behav"
GS_DIR = ANALYSIS_DIR / "global_signal"
DISTANCES_DIR = ANALYSIS_DIR / "distances"

FIG_DIR = ANALYSIS_DIR / "figures"
BEHAV_FIG_DIR = FIG_DIR / "behav"
GS_FIG_DIR = FIG_DIR / "global_signal"
KMEANS_FIG_DIR = FIG_DIR / "kmeans"
DISTANCES_FIG_DIR = FIG_DIR / "distances"

# %%
REST_TR = 0.91
TASK_TR = 1.56

# %%
SEED = 2024

# %%
NETWORK_ORDER = [
    "Default",
    "DorsAttn",
    "SalVentAttn",
    "Cont",
    "Limbic",
    "SomMot",
    "Vis",
    "Subcort",
]
NETWORK_ABBRV = {
    "Default": "DN",
    "DorsAttn": "DA",
    "SalVentAttn": "VA",
    "Cont": "CN",
    "Limbic": "LM",
    "SomMot": "SM",
    "Vis": "VS",
    "Subcort": "SC",
}

# %%
