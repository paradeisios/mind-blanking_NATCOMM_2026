#%%
from pathlib import Path
import pandas as pd

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
distances_dir = bids_dir / "derivatives" / "analysis" / "distances"

# %%
files  = distances_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"distances_metric_{metric_name}_parcel_{parcel}_cluster_{cluster}_gs_{gs}_fit-events_{fit}.csv"
            