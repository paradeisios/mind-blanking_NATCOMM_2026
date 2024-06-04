# %%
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

from nipype.algorithms.modelgen import SpecifySPMModel

from nipype.interfaces.fsl import ApplyMask

from nipype.interfaces.spm import Level1Design

from nipype import config, logging

from utils.functions import *

from IPython.display import Image

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
deriv_dir = bids_dir / "derivatives"
atlas_dir = deriv_dir / "atlas" / "schaefer_2018"

(deriv_dir / "denoise_logs").mkdir(parents=True, exist_ok=True)

config_dict = {
    "execution": {
        "remove_unnecessary_outputs": "true",
        "keep_inputs": "false",
        "poll_sleep_duration": "60",
        "stop_on_first_rerun": "false",
        "hash_method": "timestamp",
        "local_hash_check": "true",
        "create_report": "true",
        "crashdump_dir": deriv_dir / "denoise_logs",
        "use_relative_paths": "false",
        "job_finished_timeout": "5",
    },
    "logging": {
        "workflow_level": "INFO",
        "filemanip_level": "INFO",
        "interface_level": "INFO",
        "log_directory": deriv_dir / "denoise_logs",
        "log_to_file": "true",
    },
}
config.update_config(config_dict)
logging.update_logging(config)

# %%
subject_list_full = sorted(
    [x.name for x in bids_dir.glob("*") if x.name.startswith("sub") and x.is_dir()]
)

run_list = ["01", "02", "03", "04"]
atlas_list = [100, 300, 600, 1000]

atlas_list = [100]

TR = 1.56

fit_events = True
gs = False
cleaner = False
# %%
for subject in subject_list_full:
    subject_list = [subject]
    infosource = Node(
        IdentityInterface(fields=["subject_list", "run_list", "atlas_list"]),
        name="infosource",
    )
    infosource.iterables = [
        ("subject_list", subject_list),
        ("run_list", run_list),
        ("atlas_list", atlas_list),
    ]

    templates = {
        "subj_space_mask": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-brain_mask.nii.gz",
        "func": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-smooth+preproc_bold.nii.gz",
        "events_file": "events/{subject_list}/{subject_list}_task-gonogo_run-{run_list}_events.tsv",
        "conf_file": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_desc-confounds_timeseries.tsv",
        "atlas_file": "atlas/schaefer_2018/tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-{atlas_list}Parcels7Networks_dseg.nii.gz",
    }

    selectfiles = Node(SelectFiles(templates), name="selectfiles")
    selectfiles.inputs.base_directory = str(deriv_dir)

    sink = Node(DataSink(), name="sink")
    sink.inputs.base_directory = str(deriv_dir)

    glm = Node(
        Function(
            input_names=[
                "func",
                "subj_space_mask",
                "conf_file",
                "events_file",
                "TR",
                "fit_events",
                "gs",
            ],
            output_names=["glm_res"],
            function=fit_first_level_glm,
        ),
        name="glm",
    )
    glm.inputs.TR = TR
    glm.inputs.fit_events = fit_events
    glm.inputs.gs = False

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
    roi_t.inputs.gs = gs
    roi_t.inputs.fit_events = fit_events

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
    # %%
    denoise_wf = Workflow(name="denoise_wf")
    denoise_wf.base_dir = str(deriv_dir)

    denoise_wf.connect(infosource, "subject_list", selectfiles, "subject_list")
    denoise_wf.connect(infosource, "run_list", selectfiles, "run_list")
    denoise_wf.connect(infosource, "atlas_list", selectfiles, "atlas_list")

    denoise_wf.connect(selectfiles, "func", glm, "func")
    denoise_wf.connect(selectfiles, "events_file", glm, "events_file")
    denoise_wf.connect(selectfiles, "conf_file", glm, "conf_file")
    denoise_wf.connect(selectfiles, "subj_space_mask", glm, "subj_space_mask")

    denoise_wf.connect(selectfiles, "atlas_file", mask, "in_file")
    denoise_wf.connect(selectfiles, "subj_space_mask", mask, "mask_file")

    denoise_wf.connect(glm, "glm_res", bpf, "signal")

    denoise_wf.connect(infosource, "subject_list", roi_t, "subject_list")
    denoise_wf.connect(infosource, "run_list", roi_t, "run_list")
    denoise_wf.connect(infosource, "atlas_list", roi_t, "atlas_list")
    denoise_wf.connect(selectfiles, "atlas_file", roi_t, "atlas_file")
    denoise_wf.connect(bpf, "out_files", roi_t, "func")
    denoise_wf.connect(mask, "out_file", roi_t, "mask")

    if cleaner:
        denoise_wf.connect(infosource, "subject_list", clean, "subject_list")
        denoise_wf.connect(infosource, "run_list", clean, "run_list")
        denoise_wf.connect(roi_t, "done", clean, "out_name")

    denoise_wf.write_graph(
        graph2use="colored",
        simple_form=True,
        dotfilename=deriv_dir / "denoise_pipeline_full.png",
    )
    denoise_wf.write_graph(
        graph2use="flat",
        simple_form=True,
        dotfilename=deriv_dir / "denoise_pipeline_flat.png",
    )
    denoise_wf.run(plugin="MultiProc", plugin_args={"n_procs": 12})
# %%
