# %%
from pathlib import Path
from argparse import ArgumentParser

import pandas as pd
from sklearn.impute import SimpleImputer
import mne
import numpy as np

from utils.io import extend_events, load_distance_csv
from utils.cca_helper import *
from utils.parallel_helper import str2bool


# %%
parser = ArgumentParser(description="Run classification ")

parser.add_argument(
    "--parcel",
    metavar="PARCELLATION SIZE",
    nargs=1,
    type=int,
    help="Parcellation",
    choices=[100, 400],
)

parser.add_argument(
    "--gs",
    type=str2bool,
    metavar="GLOBAL SIGNAL",
    nargs=1,
    help="Whether to load data with gs regressed",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    metavar="FIT EVENTS",
    nargs=1,
    help="Whether to load data with events fit",
)

parser.add_argument(
    "--metric",
    type=str,
    nargs=1,
    metavar="CLUSTERING METRIC",
    help="Which clustering metric to analyze",
    choices=["manhattan", "cosine", "euclidean"],
)

parser.add_argument(
    "--cluster",
    type=int,
    nargs=1,
    metavar="CLUSTER",
    help="Which cluster size to analyze",
    choices=[3, 4, 5, 6, 7, 8],
)

parser.add_argument(
    "--lag",
    type=int,
    nargs=1,
    metavar="LAG",
    help="Which lag to use",
    choices=[0, 1, 2],
)

args = parser.parse_args()

parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit
metric = args.metric[0] if isinstance(args.metric, list) else args.metric
cluster = args.cluster[0] if isinstance(args.cluster, list) else args.cluster
lag = args.lag[0] if isinstance(args.lag, list) else args.lag

# %%
raw_dir = Path("/data/project/mb_monash/raw/")
bids_dir = Path("/data/project/mb_monash/bids/")

distance_dir = (
    bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "distances"
)
cca_dir = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "cca"

(cca_dir / "dataframes").mkdir(parents=True, exist_ok=True)
(cca_dir / "results").mkdir(parents=True, exist_ok=True)

# %%
# load distances
distance_df = load_distance_csv(distance_dir, parcel, gs, fit, metric, cluster)
distance_df["index"] = distance_df.index
distance_df["mental_preprobe"] = extend_events(
    distance_df, events_column="mental", how_many=6, lag=lag
)[0]
distance_df["alert_preprobe"] = extend_events(
    distance_df, events_column="alert", how_many=6, lag=lag
)[0]


sw_df = pd.read_csv(list(raw_dir.glob("*10s*"))[0])
# %%
fmri_eeg_dfs = []
for (subject, run), subj_run_sw_df in sw_df.groupby(["SubID", "Block"]):
    print(subject, run)

    subj_id = int(subject.split("MWMRI")[-1])

    # weird cases, need to be discussed with aniko, because they represent
    # blocks where participants have 18 trials in session 1 or 3, and 2 trials
    # in the following. we need to see how to allocate the dataset

    if (subj_id == 218) and (run == 1):
        continue
    if (subj_id == 218) and (run == 2):
        continue
    if (subj_id == 228) and (run == 3):
        continue
    if (subj_id == 228) and (run == 4):
        continue

    # get pattern dataset for subject and run
    subj_run_distance_df = distance_df.query("subj_ID == @subj_id & run_ID == @run")

    # append trials columns. every time we go from report != -1, preprobe
    # period to -1, which represents a question or the experimental task,
    # we increment by 1 the trial count
    count = 1
    trials = [count]

    for ii in range(1, len(subj_run_distance_df)):
        if (
            subj_run_distance_df.iloc[ii - 1]["mental_preprobe"] != "-1"
            and subj_run_distance_df.iloc[ii]["mental_preprobe"] == "-1"
        ):
            count += 1
        trials.append(count)

    subj_run_distance_df = subj_run_distance_df.assign(trials=trials)

    # filter only report periods to extract sequences of states
    # in the last 6 TR, which represent 10 seconds
    pre_subj_run_distance_df = subj_run_distance_df.query("mental_preprobe != '-1'")

    # given the difficulty of extracting slow waves from eeg-fmri, the slow
    # wave dataframe is missing some trials. usually, it is missing the first
    # trial, so we need to extract trials that exists in both dataframes
    sw_trials = subj_run_sw_df["Probe"].unique()

    # loop over each trial present in the slow wave dataframe and extract the
    # pattern sequence in each subject and pattern dataframe
    for trial in sw_trials:

        # extract trial preprobe period
        pattern_trial = trial - ((run - 1) * 10)
        trial_df = pre_subj_run_distance_df.query("trials == @pattern_trial")

        # make transition matrix dataframe
        trial_distance_df = trial_df[[f"P{center+1}" for center in range(cluster)]]
        trial_distances = pd.DataFrame([trial_distance_df.mean(axis=0)])

        # extract metrics grouped by location
        frontal_df = subj_run_sw_df.query("Probe == @trial and Elec in @FRONTAL")
        middle_df = subj_run_sw_df.query("Probe == @trial and Elec in @MIDDLE")
        back_df = subj_run_sw_df.query("Probe == @trial  and Elec in @BACK")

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

        # extract metrics across the brain
        whole_brain_electrode_df = subj_run_sw_df.query("Probe == @trial")

        whole_brain_density_df = pd.DataFrame(
            [whole_brain_electrode_df["SW_density"].values],
            columns=[
                f"EEG_{electrode}_density"
                for electrode in whole_brain_electrode_df["Elec"]
            ],
        )
        whole_brain_amplitude_df = pd.DataFrame(
            [whole_brain_electrode_df["SW_amplitude"].values],
            columns=[
                f"EEG_{electrode}_amplitude"
                for electrode in whole_brain_electrode_df["Elec"]
            ],
        )

        whole_brain_upslope_df = pd.DataFrame(
            [whole_brain_electrode_df["SW_upslope"].values],
            columns=[
                f"EEG_{electrode}_upslope"
                for electrode in whole_brain_electrode_df["Elec"]
            ],
        )

        whole_brain_downslope_df = pd.DataFrame(
            [whole_brain_electrode_df["SW_downslope"].values],
            columns=[
                f"EEG_{electrode}_downslope"
                for electrode in whole_brain_electrode_df["Elec"]
            ],
        )

        sw_metrics_df = pd.DataFrame([sw_metrics])
        fmri_eeg_df = pd.concat(
            [
                trial_distances,
                sw_metrics_df,
                whole_brain_density_df,
                whole_brain_amplitude_df,
                whole_brain_upslope_df,
                whole_brain_downslope_df,
            ],
            axis=1,
        )
        fmri_eeg_df = fmri_eeg_df.assign(sub=subj_id)
        fmri_eeg_df = fmri_eeg_df.assign(run=run)
        fmri_eeg_df = fmri_eeg_df.assign(trial=trial)
        fmri_eeg_dfs.append(fmri_eeg_df)

    n_trials_patterns = subj_run_distance_df["trials"].nunique() - 1
    n_trials_sw = len(sw_trials)
    print(
        f"Subj {subj_id}, Run {run}, PATT probes {n_trials_patterns}, SW probes {n_trials_sw}"
    )
    print(sw_trials)

# %%
fmri_eeg_df = pd.concat(fmri_eeg_dfs)

fmri_eeg_df.to_csv(
    cca_dir
    / "dataframes"
    / f"fmri-eeg_per-trial_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_10s_with_NA.csv",
    index=None,
)

fmri_eeg_zero_df = fmri_eeg_df.fillna(0)

fmri_eeg_zero_df.to_csv(
    cca_dir
    / "dataframes"
    / f"fmri-eeg_per-trial_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_10s_with_zeros.csv",
    index=None,
)

fmri_eeg_imputed = SimpleImputer().fit_transform(fmri_eeg_df)
fmri_eeg_imputed_df = pd.DataFrame(fmri_eeg_imputed, columns=fmri_eeg_df.columns)
fmri_eeg_imputed_df.to_csv(
    cca_dir
    / "dataframes"
    / f"fmri-eeg_imputed_per-trial_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_10s.csv",
    index=None,
)
# %%
import mne


montage = mne.channels.read_custom_montage(
    "/data/project/mb_monash/raw/BrainCap_MR/BrainCap MR 64 Channel/BC-MR-64.bvef"
)

ch_names = [
    (
        "Fp1"
        if n.split("_")[1] == "FP1"
        else "Fpz" if n.split("_")[1] == "FPz" else n.split("_")[1]
    )
    for n in df_filtered.columns
]

for ii in range(5):
    t_df = df_filtered.iloc[ii]
    info = mne.create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
    info.set_montage(montage)
    mne.viz.plot_topomap(
        t_df.values,
        info,
        cmap="jet",
    )
# %%
