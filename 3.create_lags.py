# %%
import pandas as pd
import numpy as np
import nibabel as nb

from pathlib import Path

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
out_dir = bids_dir / "derivatives" / "analysis" / "lags"
out_dir.mkdir(exist_ok=True, parents=True)

lags = [0, 1, 2]
# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
TR = 1.56

length = np.round(6 / 1.56).astype(int)

# %%
for lag in lags:
    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            event_file = list(
                (bids_dir / sub / "func").glob(f"*_run-0{run}_events.tsv")
            )[0]
            events = pd.read_csv(event_file, sep="\t")

            img_file = list((bids_dir / sub / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
            img = nb.load(img_file)
            img_scans = img.shape[-1]

            events["onset"] = np.floor((events["onset"] / TR)).astype(int)
            events["duration"] = np.floor((events["duration"] / TR)).astype(int)

            # get mental state reports
            pattern = "|".join(["MINDBLANK", "MINDWANDER", "ONTASK", "NORECALL"])
            state_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            state_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in state_events.iterrows():
                onset = row["onset"] + lag - 1
                state_array[onset : onset + length] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )

            # get alert reports
            pattern = "|".join(["ExAlert", "Alert", "Sleepy", "ExSleepy"])
            alert_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            alert_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in alert_events.iterrows():
                onset = row["onset"] + lag - 1
                alert_array[onset : onset + length] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )

            state_df = pd.DataFrame(state_array)
            alert_df = pd.DataFrame(alert_array)

            state_df.to_csv(
                out_dir / f"{sub}_run-0{run}_lag_{lag}_mental_array.csv",
                index=None,
            )
            alert_df.to_csv(
                out_dir / f"{sub}_run-0{run}_lag_{lag}_alert_array.csv",
                index=None,
            )


# %%
for lag in lags:
    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            event_file = list(
                (bids_dir / sub / "func").glob(f"*_run-0{run}_events.tsv")
            )[0]
            events = pd.read_csv(event_file, sep="\t")

            img_file = list((bids_dir / sub / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
            img = nb.load(img_file)
            img_scans = img.shape[-1]

            events["onset"] = np.floor((events["onset"] / TR)).astype(int)
            events["duration"] = np.floor((events["duration"] / TR)).astype(int)

            # get mental state reports
            pattern = "|".join(["MINDBLANK", "MINDWANDER", "ONTASK", "NORECALL"])
            state_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            state_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in state_events.iterrows():
                onset = row["onset"] + 4
                state_array[onset] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )

            # get alert reports
            pattern = "|".join(["ExAlert", "Alert", "Sleepy", "ExSleepy"])
            alert_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            alert_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in alert_events.iterrows():
                onset = row["onset"] + lag - 1
                alert_array[onset : onset + length] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )

            state_df = pd.DataFrame(state_array)
            alert_df = pd.DataFrame(alert_array)

            state_df.to_csv(
                out_dir / f"{sub}_run-0{run}_lag_{lag}_mental_array_length{length}.csv",
                index=None,
            )
            alert_df.to_csv(
                out_dir / f"{sub}_run-0{run}_lag_{lag}_alert_array_length{length}.csv",
                index=None,
            )
#%%
for lag in lags:
    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:

            event_file = list(
                (bids_dir / sub / "func").glob(f"*_run-0{run}_events.tsv")
            )[0]
            events = pd.read_csv(event_file, sep="\t")

            img_file = list((bids_dir / sub / "func").glob(f"*_run-0{run}_*.nii.gz"))[0]
            img = nb.load(img_file)
            img_scans = img.shape[-1]

            events["onset"] = np.floor((events["onset"] / TR)).astype(int)
            events["duration"] = np.floor((events["duration"] / TR)).astype(int)

            # get mental state reports
            pattern = "|".join(["MINDBLANK", "MINDWANDER", "ONTASK", "NORECALL"])
            state_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            state_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in state_events.iterrows():
                onset = row["onset"] + 4
                state_array[onset] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )

            # get alert reports
            pattern = "|".join(["ExAlert", "Alert", "Sleepy", "ExSleepy"])
            alert_events = events.query(
                "trial_type.str.contains(@pattern)", engine="python"
            )

            alert_array = np.repeat("-1", img_scans).astype(object)

            for ii, row in alert_events.iterrows():
                onset = row["onset"] + 4
                alert_array[onset] = (
                    row["trial_type"].split("_")[0] + f"_{sub}_{run}_{lag}_{ii}"
                )


            state_df = pd.DataFrame(state_array)
            alert_df = pd.DataFrame(alert_array)

            state_df.to_csv(
                out_dir / f"{sub}_run-0{run}_mental_array.csv",
                index=None,
            )
            alert_df.to_csv(
                out_dir / f"{sub}_run-0{run}_alert_array.csv",
                index=None,
            )

# %%
