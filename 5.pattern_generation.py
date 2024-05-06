# %%
import pandas as pd
import numpy as np
from pathlib import Path

from scipy.stats import zscore
import scipy.io as sio

from utils.patterns import *

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
out_dir = bids_dir / "derivatives" / "analysis" / "patterns"
# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
lags = [0, 1, 2]
R = 100


# %%
for lag in lags:

    idx = np.where(
        np.tril(np.ones((R, R)), k=-1)
    )  # Indices of the lower triangle of connectivity matrices
    Patterns = np.zeros(
        (int(R * (R - 1) / 2), 1)
    )  # Variable to store connectivity patterns of all time points

    subj_pointer = []
    run_pointer = []
    rep_pointer = []

    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:
            print(f"Working on {sub}, run {run}, lag {lag}")

            roi_file = list((roi_dir / sub).glob(f"Sig_file_{sub}_run_{run}.txt"))[0]
            trig_file = list(
                lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
            )[0]
            sig = np.loadtxt(roi_file)
            sig = zscore(sig, axis=1)
            sig = np.float16(sig)
            trig = pd.read_csv(trig_file)
            assert trig.shape[0] == sig.shape[1]
            # Bandpass Filtering
            sigc = np.concatenate((np.fliplr(sig), sig, np.fliplr(sig)), axis=1)
            sigf = bp_filter(sigc, fmin=0.01, fmax=0.04, TR=2.04, order=2)
            sig = sigf[:, sig.shape[1] : sig.shape[1] * 2]

            # Hilbert transform of whole signal and calculating instantaneous phase
            phi = np.angle(signal.hilbert(sig, axis=1))
            T = sig.shape[1]

            for tpoint in range(phi.shape[1]):
                patt = np.zeros((R, R))
                for i in range(R):
                    for j in range(i):
                        patt[i, j] = np.cos(adif(phi[i, tpoint], phi[j, tpoint]))
                Patterns = np.concatenate(
                    (Patterns, patt[idx].reshape((len(patt[idx]), 1))), axis=1
                )

                subj_pointer.append(sub)
                run_pointer.append(run)
            rep_pointer.append(trig["0"].values)

    Patterns = Patterns[:, 1:]
    rep_pointer = np.concatenate(rep_pointer)

    Patterns = np.float16(Patterns)
    my_dict = {
        "Patterns": Patterns,
        "Subject_Pointer": subj_pointer,
        "Run_Pointer": run_pointer,
        "Report_Pointer": rep_pointer,
    }
    out_name = out_dir / f"Patterns_parcel_{R}_lag_{lag}.mat"
    sio.savemat(out_name, my_dict)
    patterns = Patterns.T


# %%
from sklearn.cluster import KMeans
import pickle

R = 100
lag = 0
cluster_num = 4
data = sio.loadmat(list(out_dir.glob(f"Patterns_parcel_{R}_lag_{lag}.mat"))[0])

conn_patterns = data["Patterns"]
conn_patterns[np.isnan(conn_patterns)] = 0

kmeans = KMeans(n_clusters=cluster_num, n_init=500, max_iter=200).fit(conn_patterns.T)
pickle.dump(kmeans, open(out_dir / "kmeans_model_{cluster_num}.sav"), "wb")

# %%

with open(
    out_dir / "kmeans_model_{cluster_num}.pkl",
    "wb",
) as f:
    pickle.dump(kmeans, f)

# %%
