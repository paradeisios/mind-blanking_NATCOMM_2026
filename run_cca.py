# %%
from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA

from utils.io import load_mat_patterns, extend_events

# %%
warnings.filterwarnings("ignore")

# %%


frontal = [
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
middle = [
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
back = [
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


# %%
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


# %%
raw_dir = Path("/data/project/mb_monash/raw/")

bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"
cca_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "cca"

cca_dir.mkdir(parents=True, exist_ok=True)

# %%
cluster = [3, 4, 5, 6, 7]
fit_events = [False]
gs_opt = [False]
parcels = [100]
metric_names = ["manhattan", "euclidean", "cosine"]

cluster = 4
fit = False
gs = False
parcel = 100
metric = "manhattan"

# %%
# load patterns
patterns = load_mat_patterns(pattern_dir, parcel, gs, fit)

# create connectivity dataframe
df = pd.DataFrame(
    patterns["patterns"],
    columns=[f"conn_{x}" for x in range(patterns["patterns"].shape[1])],
)

# append extra columns
df["subject"] = patterns["subj_pointer"]
df["run"] = patterns["run_pointer"]
df["report"] = patterns["mental_pointer"]
df["preprobe"] = extend_events(
    df.reset_index(), events_column="report", how_many=6, lag=0
)[0]

# load kmeans file
kmeans_file = (
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
)
kmeans = sio.loadmat(kmeans_file, simplify_cells=True)

df["labels"] = kmeans["sorted_labels"]

# %%
# storage for outputs
markov_dfs = []

# load slow waves
sw_fname = raw_dir / "MW_MRI_SW_Behav_PerProbe.csv"
sw_df = pd.read_csv(sw_fname)

for (subject, run), subj_run_sw_df in sw_df.groupby(["SubID", "Block"]):
    print(subject, run)

    subj_id = subject.split("MWMRI")[-1]

    # weird cases, need to be discussed with aniko, because they represent
    # blocks where participants have 18 trials in session 1 or 3, and 2 trials
    # in the following. we need to see how to allocate the dataset

    if (subj_id == "218") and (run == 1):
        continue
    if (subj_id == "218") and (run == 2):
        continue
    if (subj_id == "228") and (run == 3):
        continue
    if (subj_id == "228") and (run == 4):
        continue

    # get pattern dataset for subject and run
    tmp = df.loc[(df["subject"] == int(subj_id)) & (df["run"] == run)]

    # append trials columns. every time we go from report != -1, preprobe
    # period to -1, which represents a question or the experimental task,
    # we increment by 1 the trial count
    trials = [1]
    count = trials[0]

    for ii in range(1, len(tmp)):
        if tmp.iloc[ii - 1]["preprobe"] != "-1" and tmp.iloc[ii]["preprobe"] == "-1":
            count += 1
        trials.append(count)

    tmp = tmp.assign(trials=trials)

    # filter only report periods to extract sequences of states
    # in the last 6 TR, which represent 10 seconds
    tmp_preprobe = tmp.query("preprobe != '-1'")

    # given the difficulty of extracting slow waves from eeg-fmri, the slow
    # wave dataframe is missing some trials. usually, it is missing the first
    # trial, so we need to extract trials that exists in both dataframes
    sw_trials = subj_run_sw_df["Probe"].unique()

    # loop over each trial present in the slow wave dataframe and extract the
    # pattern sequence in each subject and pattern dataframe
    for trial in sw_trials:

        # extract trial preprobe period
        pattern_trial = trial - ((run - 1) * 10)
        trial_df = tmp_preprobe.query("trials == @pattern_trial")
        sequence = trial_df["labels"]
        states = list(range(cluster))

        # extract transition matrix
        trans_mat = transition_matrix(sequence, cluster, n=1)
        trans_names = [f"prob_from_{i}_to_{j}" for i in states for j in states]

        # make transition matrix dataframe
        markov_df = pd.DataFrame([trans_mat.flatten()], columns=trans_names)
        markov_df = markov_df.assign(subject=subj_id)
        markov_df = markov_df.assign(run=run)
        markov_df = markov_df.assign(trial=trial)
        markov_df = markov_df.assign(report=trial_df["preprobe"].iloc[0].split("_")[0])

        frontal_df = subj_run_sw_df.query(
            "Probe == @trial and Elec in @frontal"
        ).fillna(0)
        middle_df = subj_run_sw_df.query("Probe == @trial and Elec in @middle").fillna(
            0
        )
        back_df = subj_run_sw_df.query("Probe == @trial  and Elec in @back").fillna(0)

        sw_metrics = {
            # Frontal region
            "front_amp": frontal_df["SW_amplitude"].mean(),
            "front_freq": frontal_df["SW_frequency"].mean(),
            "front_down": frontal_df["SW_downslope"].mean(),
            "front_up": frontal_df["SW_upslope"].mean(),
            # Middle region
            "middle_amp": middle_df["SW_amplitude"].mean(),
            "middle_freq": middle_df["SW_frequency"].mean(),
            "middle_down": middle_df["SW_downslope"].mean(),
            "middle_up": middle_df["SW_upslope"].mean(),
            # Back region
            "back_amp": back_df["SW_amplitude"].mean(),
            "back_freq": back_df["SW_frequency"].mean(),
            "back_down": back_df["SW_downslope"].mean(),
            "back_up": back_df["SW_upslope"].mean(),
        }

        sw_metrics_df = pd.DataFrame([sw_metrics])
        markov_df = pd.concat([markov_df, sw_metrics_df], axis=1)
        markov_dfs.append(markov_df)

    n_trials_patterns = tmp["trials"].nunique() - 1
    n_trials_sw = len(sw_trials)
    print(
        f"Subj {subj_id}, Run {run}, PATT probes {n_trials_patterns}, SW probes {n_trials_sw}"
    )
    print(sw_trials)

# %%
markov_df = pd.concat(markov_dfs)

# %%
X = markov_df[list(sw_metrics.keys())]
Y = markov_df[trans_names]

# %%
X_mc = (X - X.mean()) / (X.std())
Y_mc = (Y - Y.mean()) / (Y.std())

Y_mc.columns = [rename_columns(col) for col in Y_mc.columns]

# CCA Object and Model Fitting
ca = CCA()
X_c, Y_c = ca.fit_transform(X_mc, Y_mc)

cc_res = pd.DataFrame(
    {
        "CCX_1": X_c[:, 0],
        "CCY_1": Y_c[:, 0],
        "CCX_2": X_c[:, 1],
        "CCY_2": Y_c[:, 1],
    }
)
# %%
import seaborn as sns
import matplotlib.pyplot as plt


f, a = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(x="CCX_1", y="CCY_1", data=cc_res, ax=a[0])
sns.scatterplot(x="CCX_2", y="CCY_2", data=cc_res, ax=a[1])
for i in range(2):
    a[i].grid(True)


# %%
f, a = plt.subplots(1, 2, figsize=(20, 5), sharey=True)
sns.set_context("talk", font_scale=0.7)

dfx = pd.DataFrame({"Weight": ca.x_weights_[:, 0], "Slow_wave": X_mc.columns.to_list()})
dfy = pd.DataFrame(
    {"Weight": ca.y_weights_[:, 0], "Transitions": Y_mc.columns.to_list()}
)

sns.barplot(
    x="Slow_wave",
    y="Weight",
    data=dfx,
    ax=a[0],
    order=dfx.sort_values("Weight", ascending=False)["Slow_wave"],
)
a[0].tick_params(axis="x", which="major", rotation=45)

sns.barplot(
    x="Transitions",
    y="Weight",
    data=dfy,
    ax=a[1],
    order=dfy.sort_values("Weight", ascending=False)["Transitions"],
)

# %%
f, a = plt.subplots(1, 2, figsize=(20, 5), sharey=True)
sns.set_context("talk", font_scale=0.7)

dfx = pd.DataFrame({"Weight": ca.x_weights_[:, 1], "Slow_wave": X_mc.columns.to_list()})
dfy = pd.DataFrame(
    {"Weight": ca.y_weights_[:, 1], "Transitions": Y_mc.columns.to_list()}
)

sns.barplot(
    x="Slow_wave",
    y="Weight",
    data=dfx,
    ax=a[0],
    order=dfx.sort_values("Weight", ascending=False)["Slow_wave"],
)
a[0].tick_params(axis="x", which="major", rotation=45)

sns.barplot(
    x="Transitions",
    y="Weight",
    data=dfy,
    ax=a[1],
    order=dfy.sort_values("Weight", ascending=False)["Transitions"],
)

# %%

ccX_df = X_mc.copy()
ccX_df["CCX_1"] = X_c[:, 0]
ccX_df["CCX_2"] = X_c[:, 1]

corr_X_df = ccX_df.corr(method="pearson")

ccY_df = Y_mc.copy()
ccY_df["CCY_1"] = Y_c[:, 0]
ccY_df["CCY_2"] = Y_c[:, 1]

corr_Y_df = ccY_df.corr(method="pearson")

# %%
f, a = plt.subplots(2, figsize=(10, 8))
dfx = pd.DataFrame(
    {
        "Correlation": corr_X_df.loc[list(sw_metrics.keys()), "CCX_1"],
        "SW": list(sw_metrics.keys()),
    }
)
dfy = pd.DataFrame(
    {
        "Correlation": corr_Y_df.loc[Y_mc.columns, "CCY_1"],
        "Transitions": Y_mc.columns,
    }
)


sns.barplot(
    x="SW",
    y="Correlation",
    data=dfx,
    order=dfx.sort_values("Correlation", ascending=False)["SW"],
    ax=a[0],
)

a[0].tick_params(axis="x", which="major", rotation=45)

sns.barplot(
    x="Transitions",
    y="Correlation",
    data=dfy,
    order=dfy.sort_values("Correlation", ascending=False)["Transitions"],
    ax=a[1],
)

f.tight_layout()
# %%
f, a = plt.subplots(2, figsize=(10, 8))
dfx = pd.DataFrame(
    {
        "Correlation": corr_X_df.loc[list(sw_metrics.keys()), "CCX_2"],
        "SW": list(sw_metrics.keys()),
    }
)
dfy = pd.DataFrame(
    {
        "Correlation": corr_Y_df.loc[Y_mc.columns, "CCY_2"],
        "Transitions": Y_mc.columns,
    }
)


sns.barplot(
    x="SW",
    y="Correlation",
    data=dfx,
    order=dfx.sort_values("Correlation", ascending=False)["SW"],
    ax=a[0],
)

a[0].tick_params(axis="x", which="major", rotation=45)

sns.barplot(
    x="Transitions",
    y="Correlation",
    data=dfy,
    order=dfy.sort_values("Correlation", ascending=False)["Transitions"],
    ax=a[1],
)

f.tight_layout()  # %%

# %%
