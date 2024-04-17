# %%
import scipy.io as sio
from pathlib import Path
import pandas as pd
import json
import numpy as np

from nipype.interfaces.dcm2nii import Dcm2niix

raw = Path("/data/project/mb_monash/raw/fMRIdata")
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
stim_cols = [
    "num_block",
    "block_cond",
    "image_set",
    "num_trial",
    "seq_trial",
    "target",
    "resp",
    "stim_onset",
    "flipsec",
    "dur",
    "resp_onset",
    "nogo",
    "go",
]

probe_cols = [
    "num_probe",
    "this_probetime",
    "startProbe",  # cross
    "endProbe",  # cross end
    "num_block",
    "this_blockcond",
    "num_trial",
    "q1_response_scanner",  # 49 = task, 50 = mw, 51 = mb, 52=no_memory
    "q2_response_scanner",  # 49 = room, 50 = personal, 51 = task
    "q3_response_scanner",  # 49 = valert, 50 = alert, 51 = sleepy, 52 = vsleepy,
    "q1_present",
    "q2_present",
    "q3_present",
    "q1_button",
    "q2_button",
    "q3_button",
    "q1_response",
    "q2_response",
    "q3_response",
]
mat_file = list(times.glob(f"*{sub}*.mat"))[0]
mat = sio.loadmat(mat_file)

stim_df = pd.DataFrame(mat["test_res"], columns=stim_cols)
prob_df = pd.DataFrame(mat["probe_res"], columns=probe_cols)

for run in range(1, 5):

    t0 = mat["all_tstartblock"][0][run - 1]

    run_stims = stim_df.query(f"num_block == {run}")
    run_probs = prob_df.query(f"num_block == {run}")

    face_onset = run_stims["stim_onset"] - t0
    face_duration = np.repeat(0.5, repeats=face_onset.shape)
    face_names = np.repeat("face", face_onset.shape)

    cross_onset = face_onset + 0.001
    cross_duration = run_stims["dur"] - face_duration
    cross_names = np.repeat("cross", cross_onset.shape)

    button_onset = run_stims["resp_onset"] - t0
    button_duration = np.zeros_like(button_onset)
    button_names = np.repeat("button", button_onset.shape)

    ### from events

    # stop image
    stop_onset = run_probs["startProbe"] - t0
    stop_duration = np.repeat(0.5, repeats=stop_onset.shape)
    stop_names = np.repeat("stop", stop_onset.shape)

    # question button presses
    q_resp_onset = np.r_[
        run_probs["q1_button"], run_probs["q2_button"].dropna(), run_probs["q3_button"]
    ]
    q_resp_duration = np.zeros_like(q_resp_onset)
    q_resp_names = np.repeat("q_resp", stop_onset.shape)

    # model every response as 10 second before stop
    mb_onset = []
    on_onset = []
    mw_onset = []

    for _, row in run_probs.iterrows():

        if row["q1_response"] == 1:

            on_onset.append(row["startProbe"] - t0 - 10)

        elif row["q1_response"] == 2:

            mw_onset.append(row["startProbe"] - t0 - 10)

        elif row["q1_response"] == 3:

            mb_onset.append(row["startProbe"] - t0 - 10)

    mb_duration = np.repeat(10, mb_onset)
    on_duration = np.repeat(10, on_onset)
    mw_duration = np.repeat(10, mw_onset)

    break


# %%
