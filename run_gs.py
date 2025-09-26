# %%
from utils.gs_helper import *
from utils.parallel_helper import str2bool
from utils.io import make_events_array

import pandas as pd
import numpy as np
from scipy.stats import pearsonr

from scipy import signal
from datetime import datetime
from pathlib import Path
from argparse import ArgumentParser

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "roi"
lag_dir = (
    bids_dir / "derivatives" / "archive" / "analysis" / "with_subcortical" / "lags"
)
out_dir = (
    bids_dir
    / "derivatives"
    / "archive"
    / "analysis"
    / "analysis"
    / "with_subcortical"
    / "global_signal"
)

out_dir.mkdir(exist_ok=True, parents=True)

# %%
parser = ArgumentParser(
    description="Run classification of alert state in known participants"
)

parser.add_argument(
    "--subject", metavar="subject", nargs=1, type=str, help="Which subject to run"
)

parser.add_argument(
    "--parcel", metavar="parcel", nargs=1, type=str, help="Which parcellation to use"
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

parser.add_argument(
    "--state",
    type=str,
    nargs="?",
    help="Whether to load mental states or alertness levels",
)


args = parser.parse_args()
subject = args.subject[0] if isinstance(args.subject, list) else args.subject
parcel = args.parcel[0] if isinstance(args.parcel, list) else args.parcel
gs = args.gs[0] if isinstance(args.gs, list) else args.gs
fit = args.fit[0] if isinstance(args.fit, list) else args.fit
state = args.state[0] if isinstance(args.state, list) else args.state
# %%
runs = [1, 2, 3, 4, 22] if subject == "sub-207" else range(1, 5)

# %%
for run in runs:

    # grab lag array
    lag_file = lag_dir / f"{subject}_run-0{run}_{state}_array.csv"
    old_array = make_events_array(lag_file)

    # grab roi
    roi_file = (
        roi_dir
        / subject
        / f"Sig_file_{subject}_run_0{run}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.txt"
    )
    roi = np.genfromtxt(roi_file).T

    # extract average to create global signal
    global_signal = np.mean(roi, axis=1)

    # extract instantaneous amplitude
    amp = np.abs(signal.hilbert(global_signal))

    # create output dataframe
    amp_df = pd.DataFrame(roi, columns=[f"BOLD_{x}" for x in range(roi.shape[1])])
    amp_df["global_signal"] = global_signal
    amp_df["global_signal_amplitude"] = amp
    amp_df["events"] = old_array
    amp_df["subj_ID"] = subject
    amp_df["run_ID"] = run
    amp_df["report"] = amp_df["events"].str.split("_", expand=True)[0]

    (out_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}").mkdir(
        exist_ok=True, parents=True
    )

    amp_df.to_csv(
        out_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"{subject}_run-{run:02}_amp-per-{state}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.csv",
        index=None,
    )


iso_format_time = datetime.now().isoformat()
print(
    f"{iso_format_time} --- Finished {subject}, Parcel {parcel}, GS {gs}, Fit {fit}, State {state} "
)
