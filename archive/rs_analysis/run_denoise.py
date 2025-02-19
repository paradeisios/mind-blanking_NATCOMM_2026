# %%
import sys

sys.path.append("/home/boulakispar/Documents/GitLab/mb_monash/")


from utils.denoise_helper import *

import numpy as np
import pandas as pd
import shutil
from pathlib import Path

from nipype import (
    IdentityInterface,
    SelectFiles,
    Workflow,
    Node,
    Function,
    DataSink,
)

from nipype.interfaces.fsl import ApplyMask, GLM
from nipype import config, logging

# from IPython.display import Image

# %%
bids_dir = Path("/data/project/mb_monash/bids/rest")
deriv_dir = bids_dir / "derivatives"
atlas_dir = deriv_dir / "atlas" / "schaefer_2018" / "with_subcortical"

# %%
subject_list_full = sorted(
    [x.name for x in bids_dir.glob("*") if x.name.startswith("sub") and x.is_dir()]
)
subject_list_full.remove("sub-222")

atlas_list = [100]

TR = 0.91

gs = [True, False]

# %%
for subject_list in subject_list_full[14:]:

    subject_list = [subject_list]

    infosource = Node(
        IdentityInterface(fields=["subject_list", "atlas_list", "gs"]),
        name="infosource",
    )
    infosource.iterables = [
        ("subject_list", subject_list),
        ("atlas_list", atlas_list),
        ("gs", gs),
    ]

    templates = {
        "subj_space_mask": "fmriprep/{subject_list}/func/{subject_list}_task-Rest_*_desc-brain_mask.nii.gz",
        "func": "fmriprep/{subject_list}/func/{subject_list}_task-Rest_*_desc-smooth+preproc_bold.nii.gz",
        "conf_file": "fmriprep/{subject_list}/func/{subject_list}_task-Rest_desc-confounds_timeseries.tsv",
        "atlas_file": "atlas/schaefer_2018/with_subcortical/*_atlas-Schaefer2018_desc-{atlas_list}Parcels7Networks19Subcortical_dseg.nii.gz",
    }
    selectfiles = Node(SelectFiles(templates), name="selectfiles")
    selectfiles.inputs.base_directory = str(deriv_dir)

    sink = Node(DataSink(), name="sink")
    sink.inputs.base_directory = str(deriv_dir)

    ############################ for FSL GLM ########################
    desmat = Node(
        Function(
            input_names=[
                "subject_list",
                "run_list",
                "conf_file",
                "events_file",
                "fit_events",
                "TR",
                "res_dir",
                "gs",
            ],
            output_names=["out_name"],
            function=create_design_matrix,
        ),
        name="desmat",
    )

    desmat.inputs.TR = TR
    desmat.inputs.res_dir = deriv_dir
    desmat.inputs.run_list = "Rest"
    desmat.inputs.events_file = None
    desmat.inputs.fit_events = False

    glm = Node(GLM(), name="glm")
    glm.inputs.out_res_name = "glm_res.nii"
    glm.inputs.out_file = "glm.nii"
    glm.inputs.demean = False
    glm.inputs.output_type = "NIFTI"

    bpf = Node(
        Function(
            input_names=[
                "signal",
                "lowpass_freq",
                "highpass_freq",
                "TR",
                "kind",
                "order",
            ],
            output_names=["out_files"],
            function=bandpass_filter,
        ),
        name="bpf",
    )
    bpf.inputs.lowpass_freq = 0.09
    bpf.inputs.highpass_freq = 0.008
    bpf.inputs.TR = TR
    bpf.inputs.kind = "butter"
    bpf.inputs.order = 4

    mask = Node(ApplyMask(), name="mask")

    # ROI Time Extraction
    roi_t = Node(
        Function(
            input_names=[
                "subject_list",
                "run_list",
                "atlas_list",
                "func",
                "res_dir",
                "atlas_file",
                "mask",
                "gs",
                "fit_events",
            ],
            output_names=["done"],
            function=roi_t_extract,
        ),
        name="roi_t",
    )
    roi_t.inputs.res_dir = deriv_dir
    roi_t.inputs.run_list = "Rest"
    roi_t.inputs.fit_events = False

    clean = Node(
        Function(
            input_names=[
                "glm_name",
                "subject_list",
                "run_list",
                "res_dir",
            ],
            output_names=["done"],
            function=clean_space,
        ),
        name="clean",
    )
    clean.inputs.res_dir = deriv_dir

    denoise_wf = Workflow(name="denoise_wf")
    denoise_wf.base_dir = str(deriv_dir)

    denoise_wf.connect(infosource, "subject_list", selectfiles, "subject_list")
    denoise_wf.connect(infosource, "atlas_list", selectfiles, "atlas_list")

    denoise_wf.connect(selectfiles, "atlas_file", mask, "in_file")
    denoise_wf.connect(selectfiles, "subj_space_mask", mask, "mask_file")

    denoise_wf.connect(infosource, "subject_list", desmat, "subject_list")
    denoise_wf.connect(infosource, "gs", desmat, "gs")
    denoise_wf.connect(selectfiles, "conf_file", desmat, "conf_file")
    denoise_wf.connect(selectfiles, "func", glm, "in_file")
    denoise_wf.connect(desmat, "out_name", glm, "design")
    denoise_wf.connect(selectfiles, "subj_space_mask", glm, "mask")

    denoise_wf.connect(glm, "out_res", bpf, "signal")

    denoise_wf.connect(infosource, "subject_list", roi_t, "subject_list")
    denoise_wf.connect(infosource, "atlas_list", roi_t, "atlas_list")
    denoise_wf.connect(infosource, "gs", roi_t, "gs")
    denoise_wf.connect(selectfiles, "atlas_file", roi_t, "atlas_file")

    denoise_wf.connect(bpf, "out_files", roi_t, "func")
    denoise_wf.connect(mask, "out_file", roi_t, "mask")

    denoise_wf.run(plugin="MultiProc", plugin_args={"n_procs": 2})

    shutil.rmtree((deriv_dir / "denoise_wf"), ignore_errors=False, onerror=None)

# %%
