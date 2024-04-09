# %%
from nipype import (
    Node,
    MapNode,
    Workflow,
    IdentityInterface,
    SelectFiles,
    DataSink,
)

from nipype.interfaces import afni

from pathlib import Path

preproc_dir = Path("/data/project/mb_monash/preproc/")
subject_list = [x.name for x in preproc_dir.glob("*") if x.name.startswith("sub")]
subject_list = ["sub-205"]

scale = False

smoothing_kernel = 6

# %%
infosource = Node(IdentityInterface(fields=["subject_list"]), name="infosource")
infosource.iterables = [("subject_list", subject_list)]

templates = {"blocks": "{subject_list}/func/*desc-preproc_bold.nii.gz"}

selectfiles = Node(SelectFiles(templates), name="selectfiles")
selectfiles.inputs.base_directory = preproc_dir

# %%
# smoothing
smoothing = MapNode(afni.Merge(), name="smoothing", iterfield=["in_files"])
smoothing.inputs.blurfwhm = smoothing_kernel
smoothing.inputs.doall = True

# %%
