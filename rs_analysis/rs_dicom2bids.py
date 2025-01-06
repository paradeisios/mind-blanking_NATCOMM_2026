# %%
from pathlib import Path
import subprocess
import yaml


# %%
dicom_dir = Path("/data/project/mb_monash/raw/rest/Download/")
bids_dir = Path("/data/project/mb_monash/bids")


# %%
subject_list = [x.name.strip("s") for x in dicom_dir.glob("*")]

# %%
for sub in subject_list:

    print(sub)

    # make suibject specific rest folder
    (dicom_dir / f"s{sub}" / f"sub-{sub}").mkdir(parents=True, exist_ok=True)
    # move data to subject specific rest folder
    subprocess.run(
        [
            "cp",
            "-r",
            str(dicom_dir / f"s{sub}" / "rest"),
            str(dicom_dir / f"s{sub}" / f"sub-{sub}"),
        ]
    )

    # run bidsmapper
    subprocess.run(
        [
            "bidsmapper",
            "-a",
            str(dicom_dir / f"s{sub}"),
            str(bids_dir / "rest"),
        ]
    )

    # move
    with open(bids_dir / "rest" / "code" / "bidscoin" / "bidsmap.yaml", "r") as file:
        docs = yaml.safe_load(file)

    docs["DICOM"]["func"][0]["bids"]["task"] = "Rest"
    docs["DICOM"]["func"][0]["bids"]["dir"] = None
    docs["DICOM"]["func"][0]["meta"]["TaskName"] = "Rest"

    with open(bids_dir / "rest" / "code" / "bidscoin" / "bidsmap.yaml", "w") as newfile:
        yaml.safe_dump(docs, newfile, default_flow_style=False)

    # run bidscoiner
    subprocess.run(
        [
            "bidscoiner",
            str(dicom_dir / f"s{sub}"),
            str(bids_dir / "rest"),
        ]
    )

    # remove code
    subprocess.run(
        [
            "rm",
            "-r",
            str(bids_dir / "rest" / "code"),
        ]
    )
    # anatomical
    (bids_dir / "rest" / f"sub-{sub}" / "anat").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "cp",
            "-r",
            str(bids_dir / f"sub-{sub}" / "anat"),
            str(bids_dir / "rest" / f"sub-{sub}"),
        ]
    )
# %%
