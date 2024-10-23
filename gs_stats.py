# %%
from utils.gs_helper import *
from utils.io import extend_events

import pandas as pd
import numpy as np

from pathlib import Path

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
gs_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "global_signal"

# %%
parcel_list = [100, 400, 1000]
fit_events = [True, False]
gs = [True, False]
states = ["mental", "alert"]

# %%
parcel = 100
fit = False
gs = False
state = "alert"

#%%
# grab all files
file_list = gs_dir.glob(
    f"**/sub-*_run-*_amp-per-{state}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.csv"
)
# create dataframe
df = pd.concat([pd.read_csv(file) for file in file_list])
df = df.replace({"report": {"NORECALL": "MINDBLANK"}})

#%%
# clean dataframe
df = df.reset_index()
extended_array, time_array = extend_events(df, events_column = "report", how_many=20, lag=0)
df[f"{state}_state"] = extended_array
df["time"] = time_array
df["mean_gs_amp"] = df[np.arange(parcel+19).astype(str)].mean(1)


tmp_data = df.query(f"{state}_state != '-1'")

# %%
import seaborn as sns
import matplotlib.pyplot as plt
f,a=plt.subplots()
sns.lineplot(data=tmp_data, x="time", y="mean_gs_amp", hue=f"{state}_state", markers=True, ax=a)
a.set_xlabel("TR")
a.set_ylabel("Global signal amplitude from Hilbert")
a.set_xticks( list(range(-20+1,1,2)))
# %%
