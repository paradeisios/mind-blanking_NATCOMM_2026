# %%
import numpy as np
import pandas as pd

import nibabel as nb

from nipype.interfaces.fsl import GLM, ApplyMask
from nipype.interfaces.afni import Bandpass

from utils.denoise_helper import *

from IPython.display import Image
from pathlib import Path

# %%
res_dir = Path("/data/project/mb_monash/bids/derivatives/")
atlas_dir = res_dir / "atlas" / "schaefer_2018"

subject_list = [
    x.name for x in res_dir.glob("*") if x.name.startswith("sub") and x.is_dir()
]


TR = 1.56
# %%
for sub in subject_list:

    run_list = (
        ["01", "02", "03", "04", "022"]
        if subject_list == "sub-207"
        else ["01", "02", "03", "04"]
    )

    for run in run_list:

        for parcel in [100, 300, 600, 1000]:

            bold = f"/data/project/mb_monash/bids/derivatives/{sub}/func/{sub}_task-gonogo_run-{run}_space-MNI152NLin2009cAsym_res-2_desc-smooth+preproc_bold.nii.gz"
            img = nb.load(bold)
            imgt = img.shape[-1]

            roi = f"/data/project/mb_monash/bids/derivatives/roi/{sub}/Sig_file_{sub}_run_{run[1:]}_{parcel}Parcels7Networks.txt"
            roi = np.genfromtxt(roi)
            roit = roi.shape[1]

            print(sub, run, parcel, imgt == roit)
# %%

for lag in [0, 1, 2]:
    old = f"/data/project/mb_monash/bids/derivatives/analysis/global_signal2/all_global_per_mental_lag_{lag}.csv"
    new = f"/data/project/mb_monash/bids/derivatives/analysis/global_signal/all_global_per_mental_lag_{lag}_parcel_100.csv"

    old = pd.read_csv(old)
    new = pd.read_csv(new)

    print((old["gs_std"] != new["gs_std"]).sum())
# %%
