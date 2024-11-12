# %%
import scipy.io as sio
from pathlib import Path
import pandas as pd
import json
import numpy as np

from nipype.interfaces.dcm2nii import Dcm2niix

import nibabel as nb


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

seconds = 6

bad = {}

for file in list(raw.glob("Timing2/*")):

    sub = str(file).split("_")[2].replace("s", "sub-")
    run = str(file).split("_")[-1].split(".")[0].replace("Block", "")

    img_file = list((bids_dir / sub / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
    img = nb.load(img_file)
    img_scans = img.shape[-1]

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
            onset.append(row["Onset"])
            duration.append(0)
            ttype.append(f"{row['Type'].replace('ProbeStop', '')}_{sub}_{run}_{ii}")

    state_df = pd.DataFrame({"Onset": onset, "Duration": duration, "Type": ttype})
    state_df["Onset"] = np.floor(state_df["Onset"] / 1.56).astype(int)

    state_array = np.repeat("-1", img_scans).astype(object)
    for ii, row in state_df.iterrows():
        onset = row["Onset"]
        state_array[onset] = row["Type"]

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
    if sub == "sub-207" and run == "22":
        resp = resp.iloc[1:, :]

    onset, duration, ttype = [], [], []

    for ii, (_, row) in enumerate(stop.iterrows()):

        if resp.iloc[ii]["Duration"] <= 0 or resp.iloc[ii]["Onset"] <= 0:
            if sub in bad:
                bad[sub] += 1
            else:
                bad[sub] = 1
        else:
            onset.append(row["Onset"])
            duration.append(0)
            ttype.append(f"{resp.iloc[ii]['Type'].replace('Q3', '')}_{sub}_{run}_{ii}")

    alert_df = pd.DataFrame({"Onset": onset, "Duration": duration, "Type": ttype})
    alert_df["Onset"] = np.floor(alert_df["Onset"] / 1.56).astype(int)

    alert_array = np.repeat("-1", img_scans).astype(object)
    for ii, row in alert_df.iterrows():
        onset = row["Onset"]
        alert_array[onset] = row["Type"]

    out_name = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "lags"
    out_name.mkdir(parents=True, exist_ok=True)

    state_df = pd.DataFrame(state_array, columns=["event"])
    alert_df = pd.DataFrame(alert_array, columns=["event"])

    state_df.to_csv(
        out_name / f"{sub}_run-0{run}_mental_array.csv",
    )
    alert_df.to_csv(
        out_name / f"{sub}_run-0{run}_alert_array.csv",
    )

# %%

alert_dfs = []
mental_dfs = []

for file in list(raw.glob("Timing2/*")):

    sub = str(file).split("_")[2].replace("s", "sub-")
    run = str(file).split("_")[-1].split(".")[0].replace("Block", "")

    df = pd.read_csv(file)

    ### ADD MENTAL STATES
    q1_probe = df.query(
        'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
    )
    q1_resp = df.query('Type.str.contains("Q1Resp")', engine="python")

    if sub == "sub-218" and run == "1":
        q1_probe = q1_probe.iloc[:-1]
    if sub == "sub-208" and run == "2":
        q1_resp = q1_resp.iloc[1:]

    ### ADD MENTAL STATES
    q3_probe = df.query(
        'Type.str.contains("Q3") and not Type.str.contains("Q3Resp")', engine="python"
    )
    q3_resp = df.query('Type.str.contains("Q3Resp")', engine="python")

    assert q3_probe.shape == q3_resp.shape

    if q3_probe.shape == q1_probe.shape:
        print(
            sub, run, ((q1_probe["Onset"].values - q3_probe["Onset"].values) < 10).sum()
        )

    assert q1_probe.shape == q1_resp.shape

    mental_rt = []
    mental_state = []

    for (_, probe), (_, resp) in zip(q1_probe.iterrows(), q1_resp.iterrows()):

        if (
            probe["Duration"] > 0
            and probe["Onset"] > 0
            and probe["Onset"] < resp["Onset"]
            and resp["Type"].replace("Q1Resp", "") == probe["Type"].replace("Q1", "")
        ):
            mental_rt.append(resp["Onset"] - probe["Onset"])
            mental_state.append(probe["Type"].replace("Q1", ""))

    ### ADD MENTAL STATES
    q3_probe = df.query(
        'Type.str.contains("Q3") and not Type.str.contains("Q3Resp")', engine="python"
    )
    q3_resp = df.query('Type.str.contains("Q3Resp")', engine="python")

    assert q3_probe.shape == q3_resp.shape

    alert_rt = []
    alert_state = []

    for (_, probe), (_, resp) in zip(q3_probe.iterrows(), q3_resp.iterrows()):

        if (
            probe["Duration"] > 0
            and probe["Onset"] > 0
            and probe["Onset"] < resp["Onset"]
            and resp["Type"].replace("Q3Resp", "") == probe["Type"].replace("Q3", "")
        ):
            alert_rt.append(resp["Onset"] - probe["Onset"])
            alert_state.append(probe["Type"].replace("Q3", ""))

    tmp_mental = pd.DataFrame(
        {"mental_state": mental_state, "mental_rt": mental_rt, "sub": sub, "run": run}
    )

    tmp_alert = pd.DataFrame(
        {"alert_state": alert_state, "alert_rt": alert_rt, "sub": sub, "run": run}
    )

    mental_dfs.append(tmp_mental)
    alert_dfs.append(tmp_alert)

mental_df = pd.concat(mental_dfs)
alert_df = pd.concat(alert_dfs)

out_dir = bids_dir / "derivatives" / "behavioral"
out_dir.mkdir(parents=True, exist_ok=True)

mental_df.to_csv(out_dir / "mental_rt.csv")
alert_df.to_csv(out_dir / "alert_rt.csv")

# %%

dfs = []

for file in list(raw.glob("Timing2/*")):

    sub = str(file).split("_")[2].replace("s", "sub-")
    run = str(file).split("_")[-1].split(".")[0].replace("Block", "")

    df = pd.read_csv(file)

    ### ADD MENTAL STATES
    q1_probe = df.query(
        'Type.str.contains("Q1") and not Type.str.contains("Q1Resp")', engine="python"
    )

    ### ADD MENTAL STATES
    q3_probe = df.query(
        'Type.str.contains("Q3") and not Type.str.contains("Q3Resp")', engine="python"
    )

    q1_probe = q1_probe.query("Duration > 0 and Onset > 0")
    q3_probe = q3_probe.query("Duration > 0 and Onset > 0")

    if q1_probe.shape[0] > q3_probe.shape[0]:

        mental = []
        alert = []

        for ii, row in q3_probe.iterrows():

            closest = q1_probe.index.get_indexer([ii], method="nearest")[0]

            if np.abs(ii - q1_probe.index[closest]) < 10:
                mental.append(q1_probe.iloc[closest]["Type"])
                alert.append(row["Type"])

    elif q1_probe.shape[0] < q3_probe.shape[0]:

        mental = []
        alert = []

        for ii, row in q1_probe.iterrows():

            closest = q3_probe.index.get_indexer([ii], method="nearest")[0]

            if np.abs(ii - q3_probe.index[closest]) < 10:
                mental.append(row["Type"])
                alert.append(q3_probe.iloc[closest]["Type"])

    else:
        mental = q1_probe["Type"].values
        alert = q3_probe["Type"].values

    dfs.append(pd.DataFrame({"mental": mental, "alert": alert, "sub": sub, "run": run}))
# %%
out_dir = bids_dir / "derivatives" / "behavioral"
out_dir.mkdir(parents=True, exist_ok=True)
df = pd.concat(dfs)
df.to_csv(out_dir / "reports.csv")
# %%
