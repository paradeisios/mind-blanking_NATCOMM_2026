# %%
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

# import scipy.io as sio
import h5py
import emd
from scipy.stats import zscore

from utils.pattern_helper import *
from utils.parallel_helper import str2bool
from utils.io import make_events_array

# %%
start = time.time()
state = 2024
# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi" / "with_subcortical"
lag_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "lags"
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"

pattern_dir.mkdir(parents=True, exist_ok=True)

TR = 1.56
# %%
parser = ArgumentParser(description="Run pattern creation")

parser.add_argument(
    "--subject", metavar="subject", nargs=1, type=str, help="Which subject to run"
)

parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=int, help="Which parcellation to use."
)

parser.add_argument(
    "--gs",
    type=str2bool,
    nargs=1,
    help="Whether to use data with global signal regressed out",
)

parser.add_argument(
    "--fit",
    type=str2bool,
    nargs=1,
    help="Whether to use data with experimental events regressed out",
)

args = parser.parse_args()
subject = args.subject[0] if isinstance(args.subject, list) else args.subject
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit

# %%
n_parcels = parcel + 19 if "with_subcortical" in str(roi_dir) else parcel

idx = np.where(np.tril(np.ones((n_parcels, n_parcels)), k=-1))
Patterns = np.zeros((int(n_parcels * (n_parcels - 1) / 2), 1))

# %%
subj_pointer = []
run_pointer = []
mental_pointer = []
alert_pointer = []
runs = [1, 2, 3, 4, 22] if subject == "sub-207" else range(1, 5)

# %%
for run in runs:
    roi_file = (
        roi_dir
        / subject
        / f"Sig_file_{subject}_run_0{run}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.txt"
    )

    sig = np.loadtxt(roi_file)
    sig = zscore(sig, axis=1)
    sig = np.float16(sig)

    sigc = np.concatenate((np.fliplr(sig), sig, np.fliplr(sig)), axis=1)
    sigf = bp_filter(sigc, fmin=0.01, fmax=0.04, TR=TR, order=2)

    sig = sigf[:, sig.shape[1] : sig.shape[1] * 2]

    # EMD
    new_sig = np.zeros_like(sig)
    for roi_series in range(sig.shape[0]):
        try:
            imf = emd.sift.sift(sig[roi_series])
            new_sig[roi_series] = imf[:, 0]
        except UnboundLocalError:
            new_sig[roi_series] = np.zeros_like(sig[roi_series])

    # Hilbert transform of whole signal and calculating instantaneous phase
    phi = np.angle(signal.hilbert(new_sig, axis=1))
    T = sig.shape[1]

    for tpoint in range(phi.shape[1]):
        patt = np.zeros((n_parcels, n_parcels))
        for i in range(n_parcels):
            for j in range(i):
                patt[i, j] = np.cos(adif(phi[i, tpoint], phi[j, tpoint]))
        Patterns = np.concatenate(
            (Patterns, patt[idx].reshape((len(patt[idx]), 1))), axis=1
        )

        subj_pointer.append(subject)
        run_pointer.append(run)

    mental_lag_file = lag_dir / f"{subject}_run-0{run}_mental_array.csv"
    alert_lag_file = lag_dir / f"{subject}_run-0{run}_alert_array.csv"

    mental_array = make_events_array(mental_lag_file)
    alert_array = make_events_array(alert_lag_file)

    mental_pointer.append(mental_array)
    alert_pointer.append(alert_array)

# %%
mental_pointer = np.concatenate(mental_pointer)
alert_pointer = np.concatenate(alert_pointer)

Patterns = Patterns[:, 1:]
Patterns = np.float16(Patterns)
Patterns = Patterns.T

# %%
res = {}
res["patterns"] = Patterns
res["subj_pointer"] = np.array([x.split("-")[1] for x in subj_pointer]).astype(int)
res["run_pointer"] = np.array(run_pointer).astype(int)
res["mental_pointer"] = mental_pointer
res["alert_pointer"] = alert_pointer

# %%
out_dir = pattern_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
out_dir.mkdir(parents=True, exist_ok=True)

out_name = out_dir / f"{subject}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"

with h5py.File(out_name, "w") as h5f:
    for key, value in res.items():
        if isinstance(value, np.ndarray):
            h5f.create_dataset(key, data=value, compression="gzip")

# %%
end = time.time()

iso_format_time = datetime.now().isoformat()
print(
    f"{iso_format_time} --- Finished {subject}, Parcel {parcel}, GS {gs}, Fit {fit} --- Total time {time.strftime('%H:%M:%S', time.gmtime(end - start))}"
)
# %%
