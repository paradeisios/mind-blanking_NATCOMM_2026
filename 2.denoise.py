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
    MapNode,
    Function,
    DataSink,
)
from nipype.interfaces.fsl import GLM, ApplyMask
from nipype.interfaces.afni import Bandpass

from utils.functions import *

from IPython.display import Image

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
deriv_dir = bids_dir / "derivatives"
atlas_dir = deriv_dir / "atlas" / "schaefer_2018"

subject_list = sorted(
    [x.name for x in bids_dir.glob("*") if x.name.startswith("sub") and x.is_dir()]
)

run_list = ["01", "02", "03", "04"]
atlas_list = list(atlas_dir.glob("tpl*.nii.gz"))

TR = 1.56
# %%
infosource = Node(
    IdentityInterface(fields=["subject_list", "run_list"]),
    name="infosource",
)
infosource.iterables = [
    ("subject_list", subject_list),
    ("run_list", run_list),
]

templates = {
    "subj_space_mask": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-brain_mask.nii.gz",
    "func": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-smooth+preproc_bold.nii.gz",
    "events_file": "events/{subject_list}/{subject_list}_task-gonogo_run-{run_list}_events.tsv",
    "conf_file": "fmriprep/{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_desc-confounds_timeseries.tsv",
}

selectfiles = Node(SelectFiles(templates), name="selectfiles")
selectfiles.inputs.base_directory = str(deriv_dir)

sink = Node(DataSink(), name="sink")
sink.inputs.base_directory = str(deriv_dir)


#########
selectfiles.inputs.subject_list = "sub-205"
selectfiles.inputs.run_list = "01"
out = selectfiles.run().outputs

from nilearn.glm.first_level import FirstLevelModel


#######
for subject_list in subject_list_full:

    for atlas_file in atlas_list:

        infosource = Node(IdentityInterface(fields=["subject_list"]), name="infosource")
        infosource.iterables = [("subject_list", [subject_list])]

        templates = {
            "mask": "{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-brain_mask.nii.gz",
            "func": "{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-smooth+preproc_bold.nii.gz",
            "confounds": "{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_desc-confounds_timeseries.tsv",
        }
        selectfiles = MapNode(
            SelectFiles(templates), name="selectfiles", iterfield=["run_list"]
        )
        selectfiles.inputs.base_directory = res_dir
        selectfiles.inputs.run_list = run_list

        sink = Node(DataSink(), name="sink")
        sink.inputs.base_directory = str(res_dir)

        desmat = MapNode(
            Function(
                input_names=["confounds", "res_dir", "gs"],
                output_names=["confound_txt"],
                function=filter_confound_file,
            ),
            name="desmat",
            iterfield=["confounds"],
        )
        desmat.inputs.res_dir = res_dir
        desmat.inputs.gs = False

        glm = MapNode(GLM(), name="glm", iterfield=["design", "in_file", "mask"])
        glm.inputs.out_res_name = "glm_res.nii"
        glm.inputs.out_file = "glm.nii"
        glm.inputs.demean = False
        glm.inputs.output_type = "NIFTI"

        # Bandpass Filtering
        bpf = MapNode(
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
            iterfield=["signal"],
        )
        bpf.inputs.lowpass_freq = 0.09
        bpf.inputs.highpass_freq = 0.008
        bpf.inputs.TR = TR
        bpf.inputs.kind = "butter"
        bpf.inputs.order = 4

        # Mask atlas

        mask = MapNode(ApplyMask(), name="mask", iterfield=["mask_file"])
        mask.inputs.in_file = atlas_file

        # ROI Time Extraction
        roi_t = MapNode(
            Function(
                input_names=["atlas_file", "func", "res_dir", "subject_list", "mask"],
                output_names=["file_dir"],
                function=roi_t_extract,
            ),
            iterfield=["func", "mask"],
            name="roi_t",
        )
        roi_t.inputs.res_dir = res_dir
        roi_t.inputs.atlas_file = atlas_file

        den_workflow = Workflow(name="den_workflow")
        den_workflow.base_dir = str(res_dir)
        den_workflow.connect(infosource, "subject_list", selectfiles, "subject_list")
        den_workflow.connect(infosource, "subject_list", roi_t, "subject_list")

        den_workflow.connect(selectfiles, "confounds", desmat, "confounds")
        den_workflow.connect(selectfiles, "mask", mask, "mask_file")

        den_workflow.connect(selectfiles, "func", glm, "in_file")
        den_workflow.connect(selectfiles, "mask", glm, "mask")
        den_workflow.connect(desmat, "confound_txt", glm, "design")

        den_workflow.connect(glm, "out_res", bpf, "signal")

        den_workflow.connect(bpf, "out_files", roi_t, "func")
        den_workflow.connect(mask, "out_file", roi_t, "mask")

        # den_workflow.connect(glm, "out_res", sink, "glm.@out_res")
        # den_workflow.connect(glm, "out_file", sink, "glm.@out_file")
        # den_workflow.connect(bpf, "out_files", sink, "bpf.@bpf_filt")
        # den_workflow.connect(roi_t, "file_dir", sink, "roi.@file_name")

        den_workflow.write_graph(
            graph2use="colored",
            simple_form=True,
            dotfilename=res_dir / "denoise_pipeline_full.png",
        )
        den_workflow.write_graph(
            graph2use="flat",
            simple_form=True,
            dotfilename=res_dir / "denoise_pipeline_flat.png",
        )

        Image(filename=res_dir / "denoise_pipeline_full.png")
        den_workflow.run(plugin="MultiProc", plugin_args={"n_procs": 4})

        shutil.rmtree(res_dir / "den_workflow")

# %%
