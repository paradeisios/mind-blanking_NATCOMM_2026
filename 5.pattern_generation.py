# %%
from utils.patterns import *

from sklearn.cluster import KMeans

import pandas as pd
import numpy as np
from scipy.stats import zscore
import scipy.io as sio

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

state = 2024

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"
out_dir = bids_dir / "derivatives" / "analysis" / "patterns"
# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
lags = [0, 1, 2]
parcels = [100, 300, 600, 1000]
clusters = [3, 4, 5, 6, 7]
networks = ["Default", "DorsAttn", "SalVentAttn", "Cont", "Limbic", "SomMot", "Vis"]
plot_names = [
    "Default",
    "Dorsal",
    "Ventral",
    "Control",
    "Limbic",
    "Somatomotor",
    "Visual",
]
# %%
for R in parcels:

    idx = np.where(
        np.tril(np.ones((R, R)), k=-1)
    )  # Indices of the lower triangle of connectivity matrices
    Patterns = np.zeros(
        (int(R * (R - 1) / 2), 1)
    )  # Variable to store connectivity patterns of all time points

    subj_pointer = []
    run_pointer = []

    mental_lag0 = []
    mental_lag1 = []
    mental_lag2 = []

    alert_lag0 = []
    alert_lag1 = []
    alert_lag2 = []

    pbar = tqdm(total=len(subject_list), desc=f"Parcellation {R}")

    for sub in subject_list:
        runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
        for run in runs:
            roi_file = list(
                (roi_dir / sub).glob(
                    f"Sig_file_{sub}_run_{run}_{R}Parcels7Networks.txt"
                )
            )[0]

            sig = np.loadtxt(roi_file)
            sig = zscore(sig, axis=1)
            sig = np.float16(sig)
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

            for lag in lags:
                mental_file = list(lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental*"))[
                    0
                ]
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

        pbar.update(1)

    Patterns = Patterns[:, 1:]
    Patterns = np.float16(Patterns)

    my_dict = {
        "Patterns": Patterns,
        "Subject_Pointer": subj_pointer,
        "Run_Pointer": run_pointer,
        "Mental_lag_0": np.concatenate(mental_lag0),
        "Mental_lag_1": np.concatenate(mental_lag1),
        "Mental_lag_2": np.concatenate(mental_lag2),
        "Alert_lag_0": np.concatenate(alert_lag0),
        "Alert_lag_1": np.concatenate(alert_lag1),
        "Alert_lag_2": np.concatenate(alert_lag2),
    }
    out_name = out_dir / f"Patterns_parcel_{R}.mat"
    sio.savemat(out_name, my_dict)

# %%
for parcel in parcels:

    pattern_file = out_dir / f"Patterns_parcel_{parcel}.mat"
    data = sio.loadmat(pattern_file)
    conn_patterns = data["Patterns"]
    conn_patterns[np.isnan(conn_patterns)] = 0

    for cluster in clusters:

        print(f"Working on parcel {parcel}, cluster {cluster}")
        kmeans = KMeans(
            n_clusters=cluster, n_init=500, max_iter=200, random_state=state
        ).fit(conn_patterns.T)
        with open(out_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "wb") as f:
            pickle.dump(kmeans, f)


# %%
import matplotlib.pyplot as plt
import seaborn as sns


for parcel in parcels:
    for cluster in clusters:

        with open(
            out_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "rb"
        ) as model:
            kmeans = pickle.load(model)

        order_file = (
            atlas_dir
            / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
        )
        order = pd.read_csv(order_file, sep="\t")

        # create connectivity matrixes
        idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
        patts = np.zeros((parcel, parcel, cluster))
        for i in range(cluster):
            patts[:, :, i][idx] = kmeans.cluster_centers_[i, :]
            patts[:, :, i] = patts[:, :, i] + patts[:, :, i].T

        # fix ordering
        new_order = []
        inds = {}
        curr = 0
        lims = {}
        for network in networks:
            new = order["name"].loc[order["name"].str.contains(network)].index.values
            new_order.append(new)
            inds[network] = int(len(new) / 2) + curr
            lims[network] = [curr, len(new) + curr]
            curr += len(new)
        new_order = np.concatenate(new_order)

        cents = np.zeros_like(patts)
        for i in range(cluster):
            cents[:, :, i] = patts[new_order, :, i][:, new_order]

        stability_order = np.array(
            [np.std(cents[:, :, i]) for i in range(cents.shape[2])]
        )

        # plot matrixes
        f, a = plt.subplots(1, cluster, figsize=(20, 5))

        for i, order in enumerate(stability_order.argsort()[::-1]):
            sns.heatmap(
                cents[:, :, order],
                cmap="RdBu_r",
                ax=a[i],
                vmin=-1,
                vmax=1,
                square=True,
                cbar=False,
            )
            a[i].set_yticks(list(inds.values()), plot_names)
            a[i].set_xticks(list(inds.values()), plot_names)

            a[i].tick_params(axis="both", which="major", labelsize=12)

            a[i].set_xticklabels(a[i].get_xticklabels(), rotation=45)
            a[i].set_yticklabels(a[i].get_yticklabels(), rotation=15)

            # add square boxes to track networks
            for network in lims.keys():
                a[i].hlines(
                    lims[network][0],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].hlines(
                    lims[network][1],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].vlines(
                    lims[network][0],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].vlines(
                    lims[network][1],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )

        f.suptitle(f"Parcel={parcel}, k={cluster}", fontsize=20)
        f.tight_layout()


# %%
