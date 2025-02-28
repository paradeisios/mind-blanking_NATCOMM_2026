#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-23
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging


# %%
from pathlib import Path
import scipy.io as sio

# %%


def load_mat_files(conn_dir, task_name, remove_gs, remove_task, n_roi):

    if task_name == "rest":
        search_template = (
            f"sub-*_task-rest_desc-regressGS-{remove_gs}_nROI-{n_roi}_IPC.mat"
        )
    else:
        search_template = f"sub-*_task-gonogo_run-0*_desc-regressGS-{remove_gs}_regressTask-{remove_task}_nROI-{n_roi}_IPC.mat"

    files = sorted(conn_dir.glob(f"*/{search_template}"))
