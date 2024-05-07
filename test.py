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
res_dir = Path("/data/project/mb_monash/bids/derivatives/")

subject_list = [
    x.name for x in res_dir.glob("*") if x.name.startswith("sub") and x.is_dir()
]

atlas_list = [100, 300, 600, 1000]
run_list = ["01", "02", "03", "04"]
TR = 1.56


def save_run(x, y, z):

    x = x.split("/")[-1].split("_")[0]
    y = y.split("/")[-1].split("_")[2]
    z = z.split("/")[-1].split("_")[-2]

    with open(f"{x}_{y}_{z}.txt", "w") as file:
        file.write("")


# %%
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
    "func": "{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_space-*_desc-smooth+preproc_bold.nii.gz",
    "confounds": "{subject_list}/func/{subject_list}_task-gonogo_run-{run_list}_desc-confounds_timeseries.tsv",
    "atlas_file": "atlas/schaefer_2018/*_desc-{atlas_list}Parcels7Networks_dseg.nii.gz",
}
selectfiles = Node(SelectFiles(templates), name="selectfiles")
selectfiles.inputs.base_directory = res_dir

printer = Node(
    Function(input_names=["x", "y", "z"], output_names=[""], function=save_run),
    name="printer",
)
# %%
testflow = Workflow(name="testflow")
testflow.base_dir = "/home/boulakispar/Desktop"

testflow.connect(infosource, "subject_list", selectfiles, "subject_list")
testflow.connect(infosource, "run_list", selectfiles, "run_list")
testflow.connect(infosource, "atlas_list", selectfiles, "atlas_list")

testflow.connect(selectfiles, "func", printer, "x")
testflow.connect(selectfiles, "confounds", printer, "y")
testflow.connect(selectfiles, "atlas_file", printer, "z")

testflow.run()
# %%
