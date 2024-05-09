# %%
from utils.ml import *

from pathlib import Path

import pandas as pd
import numpy as np

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "patterns"

parcel = 100
# %%
df = get_pattern_dataset(parcel, pattern_dir)

# %%
