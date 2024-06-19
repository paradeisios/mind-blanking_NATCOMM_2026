# %%
import scipy.io as sio
from pathlib import Path
import pandas as pd
import json
import numpy as np

from nipype.interfaces.dcm2nii import Dcm2niix

from utils.constants import STIM_COLS, PROBE_COLS

raw = Path("/data/project/mb_monash/raw")
bids_dir = Path("/data/project/mb_monash/bids")
times = Path("/data/project/mb_monash/raw/RawBehavFiles/")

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

    anat = list((raw / "Download" / sub / "anat").glob("*.dcm"))
    anat = sorted(anat, key=lambda x: int(str(x).split("-")[-2]))

    converter = Dcm2niix()
    converter.inputs.source_names = anat
    converter.inputs.output_dir = bids_dir / f"sub-{sub.strip('s')}" / "anat"
    converter.inputs.out_filename = f"sub-{sub.strip('s')}_T1w"

    converter.run()

    # functional

    for run in range(1, 5):

        func = list((raw / "Download" / sub / "func" / f"Block{run}").glob("*.dcm"))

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

func = list((raw / "Download" / "s207" / "func" / f"Block2-2").glob("*.dcm"))
func = sorted(func, key=lambda x: int(str(x).split("-")[-2]))

converter = Dcm2niix()
converter.inputs.source_names = func
converter.inputs.output_dir = bids_dir / f"sub-{sub.strip('s')}" / "func"
converter.inputs.out_filename = "sub-207_task-gonogo_run-022_bold".format()

converter.run()

json_name = bids_dir / "sub-207" / "func" / "sub-207_task-gonogo_run-022_bold.json"

with open(json_name, "r") as jsonFile:
    data = json.load(jsonFile)

data["TaskName"] = "gonogo"

with open(json_name, "w") as jsonFile:
    json.dump(data, jsonFile)

make_dataset_description(bids_dir)
make_participants(bids_dir, subject_list)
make_readme(bids_dir)

# %%

seconds = 10

bad = {}

for file in list(raw.glob("Timing2/*")):

    sub = str(file).split("_")[2].replace("s", "sub-")
    run = str(file).split("_")[-1].split(".")[0].replace("Block", "")

    df = pd.read_csv(file)

    ### ADD MENTAL STATES
    resp = df.query(
        'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
    )
    stop = df.query('Type.str.contains("Stop")', engine="python")

    assert resp.shape == stop.shape

    onset, duration, ttype = [], [], []

    for ii, (_, row) in enumerate(stop.iterrows()):

        if resp.iloc[ii]["Duration"] <= 0 or resp.iloc[ii]["Onset"] <= 0:
            if sub in bad:
                bad[sub] += 1
            else:
                bad[sub] = 1
        else:
            onset.append(row["Onset"] - seconds)
            duration.append(seconds)
            ttype.append(row["Type"].replace("ProbeStop", ""))

    state_df = pd.DataFrame({"Onset": onset, "Duration": duration, "Type": ttype})

    # ### ADD ALERTNESS
    resp = df.query(
        'Type.str.contains("Q3") and not Type.str.contains("Resp")', engine="python"
    )

    if sub == "sub-208" and run == "2":
        resp = resp.iloc[1:, :]
    if sub == "sub-218" and run == "1":
        stop = stop.iloc[:-1, :]
    if sub == "sub-207" and run == "2":
        stop = stop.iloc[:-1, :]
    # if sub == "sub-207" and run == "22":
    #     resp = stop.iloc[1:, :]

    print(sub, run, resp.shape == stop.shape)

    onset, duration, ttype = [], [], []

    for ii, (_, row) in enumerate(stop.iterrows()):

        if resp.iloc[ii]["Duration"] <= 0 or resp.iloc[ii]["Onset"] <= 0:
            if sub in bad:
                bad[sub] += 1
            else:
                bad[sub] = 1
        else:
            onset.append(row["Onset"] - seconds)
            duration.append(seconds)
            ttype.append(resp.iloc[ii]["Type"].replace("Q3", ""))

    alert_df = pd.DataFrame({"Onset": onset, "Duration": duration, "Type": ttype})

    ###### FIX DATAFRAME
    new_df = df.copy()
    new_df["Type"].loc[new_df["Type"].str.contains("Probe")] = "StopScreen"
    new_df["Type"].loc[new_df["Type"].str.contains("Q1")] = [
        "Q1Resp" if "Q1Resp" in x else "Q1"
        for x in new_df["Type"].loc[new_df["Type"].str.contains("Q1")]
    ]

    new_df["Type"].loc[new_df["Type"].str.contains("Q2")] = [
        "Q2Resp" if "Q2Resp" in x else "Q2"
        for x in new_df["Type"].loc[new_df["Type"].str.contains("Q2")]
    ]
    new_df["Type"].loc[new_df["Type"].str.contains("Q3")] = [
        "Q3Resp" if "Q3Resp" in x else "Q3"
        for x in new_df["Type"].loc[new_df["Type"].str.contains("Q3")]
    ]

    new_df = new_df.query("Duration>=0")

    out = pd.concat([new_df, state_df, alert_df])
    out = out.sort_values("Onset")

    out = out.rename(
        columns={"Onset": "onset", "Duration": "duration", "Type": "trial_type"}
    )

    out_name = bids_dir / "derivatives" / "events" / sub
    out_name.mkdir(parents=True, exist_ok=True)

    out.to_csv(
        out_name / f"{sub}_task-gonogo_run-0{run}_events.tsv", sep="\t", index=None
    )

    out.to_csv(
        bids_dir / sub / "func" / f"{sub}_task-gonogo_run-0{run}_events.tsv",
        sep="\t",
        index=None,
    )


# %%
