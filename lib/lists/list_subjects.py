# %%
import sys

sys.path.append("./")
from lib.constants import BIDS_DIR

# %%
subject_list = [x.name for x in list(BIDS_DIR.glob("sub-*")) if x.is_dir()]
for subject in subject_list:
    print(subject)
# %%
