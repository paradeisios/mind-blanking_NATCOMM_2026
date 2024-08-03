# %%
from utils.pattern_helper import *
from utils.parallel_helper import str2bool

import pandas as pd
import numpy as np
from scipy.stats import zscore
import scipy.io as sio

from pathlib import Path

from argparse import ArgumentParser

import emd

state = 2024

# %%
parser = ArgumentParser(description="Run pattern creation")

parser.add_argument(
    "--sub", metavar="sub", nargs=1, type=str, help="Which subject to run"
)

parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=int, help="Parcellation to choose."
)


parser.add_argument(
    "--gs",
    type=str2bool,
    nargs="?",
    help="Whether to load data with gs regressed",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    nargs="?",
    help="Whether to load data with events fit",
)

args = parser.parse_args()
sub = args.sub
parcel = args.parcel
gs = args.gs
fit = args.fit

if isinstance(parcel, list):
    parcel = parcel[0]

if isinstance(sub, list):
    sub = sub[0]

if isinstance(gs, list):
    gs = gs[0]

if isinstance(fit, list):
    fit = fit[0]

print(gs, fit)
# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
out_dir = bids_dir / "derivatives" / "analysis" / "patterns"

out_dir.mkdir(parents=True, exist_ok=True)

lags = [0, 1, 2]
TR = 1.56

true_parcel = parcel + 0  # account for subcortical by adding 19
# %%
idx = np.where(
    np.tril(np.ones((true_parcel, true_parcel)), k=-1)
)  # Indices of the lower triangle of connectivity matrices
Patterns = np.zeros(
    (int(true_parcel * (true_parcel - 1) / 2), 1)
)  # Variable to store connectivity patterns of all time points

subj_pointer = []
run_pointer = []

mental_lag0 = []
mental_lag1 = []
mental_lag2 = []

alert_lag0 = []
alert_lag1 = []
alert_lag2 = []

runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
for run in runs:
    roi_file = list(
        (roi_dir / sub).glob(
            f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.txt"
        )
    )[0]

    sig = np.loadtxt(roi_file)
    sig = zscore(sig, axis=1)
    sig = np.float16(sig)
    # Bandpass Filtering
    sigc = np.concatenate((np.fliplr(sig), sig, np.fliplr(sig)), axis=1)
    sigf = bp_filter(sigc, fmin=0.01, fmax=0.04, TR=TR, order=2)

    sig = sigf[:, sig.shape[1] : sig.shape[1] * 2]

    # EMD
    new_sig = np.zeros_like(sig)
    for roi_series in range(sig.shape[0]):
        imf = emd.sift.sift(sig[roi_series])
        new_sig[roi_series] = imf[:, 0]

    # Hilbert transform of whole signal and calculating instantaneous phase
    phi = np.angle(signal.hilbert(new_sig, axis=1))
    T = sig.shape[1]

    for tpoint in range(phi.shape[1]):
        patt = np.zeros((true_parcel, true_parcel))
        for i in range(true_parcel):
            for j in range(i):
                patt[i, j] = np.cos(adif(phi[i, tpoint], phi[j, tpoint]))
        Patterns = np.concatenate(
            (Patterns, patt[idx].reshape((len(patt[idx]), 1))), axis=1
        )

        subj_pointer.append(sub)
        run_pointer.append(run)

    for lag in lags:
        mental_file = list(lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental*"))[0]
        mental_df = pd.read_csv(mental_file)

        alert_file = list(lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert*"))[0]
        alert_df = pd.read_csv(alert_file)

        if lag == 0:
            mental_lag0.append(mental_df["0"].values)
            alert_lag0.append(alert_df["0"].values)
        elif lag == 1:
            mental_lag1.append(mental_df["0"].values)
            alert_lag1.append(alert_df["0"].values)
        elif lag == 2:
            mental_lag2.append(mental_df["0"].values)
            alert_lag2.append(alert_df["0"].values)


Patterns = Patterns[:, 1:]
Patterns = np.float16(Patterns)
Patterns = Patterns.T

patt_df = pd.DataFrame(
    Patterns, columns=[f"conn_{x}" for x in range(Patterns.shape[1])]
)
patt_df["sub"] = subj_pointer
patt_df["run"] = run_pointer

patt_df["mental_lag0"] = np.concatenate(mental_lag0)
patt_df["mental_lag1"] = np.concatenate(mental_lag1)
patt_df["mental_lag2"] = np.concatenate(mental_lag2)

patt_df["alert_lag0"] = np.concatenate(alert_lag0)
patt_df["alert_lag1"] = np.concatenate(alert_lag1)
patt_df["alert_lag2"] = np.concatenate(alert_lag2)

out_name = (
    out_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"{sub}_parcel_{parcel}_gs_{gs}_fit_events_{fit}_patterns.csv.gz"
)
(out_dir / f"parcel_{100}" / f"gs_{gs}" / f"fit_events_{fit}").mkdir(
    parents=True, exist_ok=True
)
patt_df.to_csv(out_name, index=None, compression="gzip")
