# %%
import sys

sys.path.append("./")
from lib.constants import BIDS_DIR

# %%
subject_list = [x.name for x in list(BIDS_DIR.glob("sub-*")) if x.is_dir()]
subject_list.remove("sub-222")
for subject in subject_list:
    print(subject)
# %%
