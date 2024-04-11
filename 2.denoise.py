# %%
import numpy as np
import pandas as pd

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
from nipype.interfaces.fsl import GLM

from utils.functions import *

# %%
res_dir = Path("/data/project/mb_monash/res/preproc")
subject_list = [
    x.name for x in res_dir.glob("*") if x.name.startswith("sub") and x.is_dir()
]

# %%
infosource = Node(IdentityInterface(fields=["subject_list"]), name="infosource")
infosource.iterables = [("subject_list", subject_list)]

templates = {
    "func": "{subject_list}/func/{subject_list}_*_desc-smooth+preproc_bold.nii.gz",
    "confounds": "{subject_list}/func/{subject_list}_*_desc-confounds_timeseries.tsv",
}
selectfiles = Node(SelectFiles(templates), name="selectfiles")
selectfiles.inputs.base_directory = res_dir

sink = Node(DataSink(), name="sink")
sink.inputs.base_directory = str(res_dir)

# %%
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


glm = MapNode(GLM(), name="glm", iterfield=["design", "in_file"])
glm.inputs.output_type = "NIFTI"
glm.inputs.demean = False


# %%
den_workflow = Workflow(name="den_workflow")
den_workflow.base_dir = str(res_dir)
den_workflow.connect(infosource, "subject_list", selectfiles, "subject_list")

den_workflow.connect(selectfiles, "confounds", desmat, "confounds")

den_workflow.connect(selectfiles, "func", glm, "in_file")
den_workflow.connect(desmat, "confound_txt", glm, "design")


den_workflow.connect(glm, "out_res", sink, "glm.@res")
den_workflow.connect(glm, "out_file", sink, "glm.@betas")

# %%
den_workflow.run()

# %%
