from collections import OrderedDict

import numpy as np
import pandas as pd
import mne

FRONTAL = [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "F7",
    "F8",
    "Fz",
    "AF3",
    "AF4",
    "AF7",
    "AF8",
    "F1",
    "F2",
    "Fpz",
]
MIDDLE = [
    "C3",
    "C4",
    "Cz",
    "FC1",
    "FC2",
    "CP1",
    "CP2",
    "FC5",
    "FC6",
    "CP5",
    "CP6",
    "C1",
    "C2",
    "FC3",
    "FC4",
    "CP3",
    "CP4",
    "C5",
    "C6",
    "TP9",
    "TP10",
    "FT7",
    "FT8",
    "TP7",
    "TP8",
    "FT9",
    "FT10",
    "CPz",
]
BACK = [
    "P3",
    "P4",
    "O1",
    "O2",
    "Pz",
    "Oz",
    "POz",
    "PO3",
    "PO4",
    "P1",
    "P2",
    "P5",
    "P6",
    "PO7",
    "PO8",
]


def rename_columns(col):
    # Extract the indices after "from_" and "to_"
    parts = col.split("_")
    return f"f{parts[-3]}t{parts[-1]}"


# Define a function to calculate transition counts within each group
def count_transitions(group):
    count = 0
    transition_counts = []

    # Iterate within each group to detect non-`-1` to `-1` transitions
    for i in range(len(group)):
        if (
            i > 0
            and group.iloc[i - 1]["preprobe"] != "-1"
            and group.iloc[i]["preprobe"] == "-1"
        ):
            count += 1  # Increment count at each transition
        transition_counts.append(count)

    # Add the transition counts as a new column in the group
    group["trials"] = transition_counts
    return group


def transition_matrix(arr, nstates, n=1):

    M = np.zeros(shape=(nstates, nstates))

    for i, j in zip(arr, arr[1:]):
        M[i, j] += 1

    return np.nan_to_num((M.T / M.sum(axis=1)).T)


def get_montage():
    montage = mne.channels.read_custom_montage(
        "/data/project/mb_monash/raw/BrainCap_MR/BrainCap MR 64 Channel/BC-MR-64.bvef"
    )
    ch_pos = montage.get_positions()["ch_pos"]
    to_remove = {"GND", "REF", "ECG"}
    filtered = OrderedDict(
        (k, v)
        for k, v in montage.get_positions()["ch_pos"].items()
        if k not in to_remove
    )
    return mne.channels.make_dig_montage(ch_pos=filtered)
