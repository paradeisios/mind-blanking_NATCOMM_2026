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

templates = {
    "blocks": "{subject_list}/func/*desc-preproc_bold.nii.gz",
    "masks": "{subject_list}/func/*desc-brain_mask.nii.gz",
}
selectfiles = Node(SelectFiles(templates), name="selectfiles")
selectfiles.inputs.base_directory = preproc_dir

sink = Node(DataSink(base_directory=str(preproc_dir)), name="sink")

# %%
# smoothing
smoothing = MapNode(afni.Merge(), name="smoothing", iterfield=["in_files"])
smoothing.inputs.blurfwhm = smoothing_kernel
smoothing.inputs.doall = True

# scaling
tstat = MapNode(afni.TStat(), name="tstat", iterfield=["in_file"])
calc = MapNode(
    afni.Calc(), name="calc", iterfield=["in_file_a", "in_file_b", "in_file_c"]
)
calc.inputs.expr = "c * min(200, a/b*100)*step(a)*step(b)"

# %%
wf = Workflow(name="wf", base_dir=str(preproc_dir))
wf.connect(infosource, "subject_list", selectfiles, "subject_list")
wf.connect(selectfiles, "blocks", smoothing, "in_files")

if scale:
    wf.connect(smoothing, "out_file", tstat, "in_file")
    wf.connect(smoothing, "out_file", calc, "in_file_a")
    wf.connect(tstat, "out_file", calc, "in_file_b")
    wf.connect(selectfiles, "masks", smoothing, "in_file_c")
    wf.connect(calc, "out_file", sink, "scale.@smooth_scale")
else:
    wf.connect(smoothing, "out_file", sink, "smooth.@smooth")

# %%
