from pathlib import Path

# %%
SRC_DIR = Path("/data/project/mb_monash/")

RAW_DIR = SRC_DIR / "raw"
BIDS_DIR = SRC_DIR / "bids"
ATLAS_DIR = SRC_DIR / "atlas"

DERIVATIVES_DIR = BIDS_DIR / "derivatives"

FMRIPREP_DIR = DERIVATIVES_DIR / "fmriprep"
DENOISE_DIR = DERIVATIVES_DIR / "denoise"
ANALYSIS_DIR = DERIVATIVES_DIR / "analysis"

DENOISE_DIR = ANALYSIS_DIR / "denoise"
ROI_DIR = ANALYSIS_DIR / "ROI_timeseries"
CONN_DIR = ANALYSIS_DIR / "coherence_mats"
KMEANS_DIR = ANALYSIS_DIR / "kmeans"

# %%
REST_TR = .91
TASK_TR = 1.56