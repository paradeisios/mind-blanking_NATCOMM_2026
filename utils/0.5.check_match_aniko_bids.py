# %%
from pathlib import Path
import nibabel as nb
from nipype.interfaces.dcm2nii import Dcm2niix

raw = Path("/data/project/mb_monash/raw/fMRIdata")
bids = Path("/data/project/mb_monash/bids")
preproc = Path("/data/project/mb_monash/res/preproc")

subject_list = [x.name.strip("s") for x in raw.glob("*")]
# %%

for sub in subject_list:

    for run in range(1, 5):

        raw_len = len(list((raw / f"s{sub}" / "func" / f"Block{run}").glob("f*.nii")))

        if sub == "207" and run == 2:
            raw_len = len(
                list((raw / f"s{sub}" / "func" / f"Block2-{run}").glob("f*.nii"))
            )

        bids_file = nb.load(
            list((bids / f"sub-{sub}" / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
        )
        bids_len = bids_file.header.get_data_shape()[-1]

        print(sub, run, raw_len, bids_len, raw_len == bids_len)

# %%

for sub in subject_list:

    for run in range(1, 5):

        bids_file = nb.load(
            list((bids / f"sub-{sub}" / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
        )
        bids_len = bids_file.header.get_data_shape()[-1]

        preproc_file = nb.load(
            list((preproc / f"sub-{sub}" / "func").glob(f"*_run-0{run}*scaled*"))[0]
        )
        preproc_len = preproc_file.header.get_data_shape()[-1]

        print(sub, run, raw_len, bids_len, preproc_len == bids_len)
