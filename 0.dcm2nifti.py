# %%
from pathlib import Path
import pandas as pd
import json

from nipype.interfaces.dcm2nii import Dcm2niix

raw = Path("/data/project/mb_monash/raw/fMRIdata")
bids_dir = Path("/data/project/mb_monash/bids")

subject_list = [x.name for x in raw.glob("*")]


# %%
def make_participants(bids_dir, subject_list):
    df = pd.DataFrame({"participant_id": [f"sub-{x.strip('s')}" for x in subject_list]})
    df.to_csv(bids_dir / "participants.tsv", index=None, sep="\t")


def make_readme(bids_dir):

    with open(bids_dir / "README.md", "w") as file:
        file.write("Empty readme to be filled")


def make_dataset_description(bids_dir):

    data = {
        "Name": "Monash",
        "BIDSVersion": "1.8.0",
        "Authors": ["", "", ""],
    }

    with open(bids_dir / "dataset_description.json", "w") as jsonFile:
        json.dump(data, jsonFile)


# %%
for sub in subject_list:

    print(sub)
    # create save

    (bids_dir / f"sub-{sub.strip('s')}" / "anat").mkdir(exist_ok=True, parents=True)
    (bids_dir / f"sub-{sub.strip('s')}" / "func").mkdir(exist_ok=True, parents=True)

    # anatomical

    anat = list((raw / sub / "anat").glob("*.dcm"))
    anat = sorted(anat, key=lambda x: int(str(x).split("-")[-2]))

    converter = Dcm2niix()
    converter.inputs.source_names = anat
    converter.inputs.output_dir = bids_dir / f"sub-{sub.strip('s')}" / "anat"
    converter.inputs.out_filename = f"sub-{sub.strip('s')}_T1w"

    converter.run()

    # functional

    for run in range(1, 5):

        func = list((raw / sub / "func" / f"Block{run}").glob("*.dcm"))

        if sub == "s207" and run == 2:
            func = list((raw / sub / "func" / f"Block2-{run}").glob("*.dcm"))

        func = sorted(func, key=lambda x: int(str(x).split("-")[-2]))

        converter = Dcm2niix()
        converter.inputs.source_names = func
        converter.inputs.output_dir = bids_dir / f"sub-{sub.strip('s')}" / "func"
        converter.inputs.out_filename = "{}_task-gonogo_run-{:02d}_bold".format(
            f"sub-{sub.strip('s')}", run
        )

        converter.run()

        json_name = (
            bids_dir
            / f"sub-{sub.strip('s')}"
            / "func"
            / "{}_task-gonogo_run-{:02d}_bold.json".format(f"sub-{sub.strip('s')}", run)
        )

        with open(json_name, "r") as jsonFile:
            data = json.load(jsonFile)

        data["TaskName"] = "gonogo"

        with open(json_name, "w") as jsonFile:
            json.dump(data, jsonFile)

make_dataset_description(bids_dir)
make_participants(bids_dir, subject_list)
make_readme(bids_dir)
# %%
