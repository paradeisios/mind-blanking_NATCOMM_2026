# %%
import sys

sys.path.append("./")
from lib.constants import FMRIPREP_DIR

# %%
subject_list = [x.name for x in list(FMRIPREP_DIR.glob("sub-*")) if x.is_dir()]
subject_list = ["sub-206"]
for subject in subject_list:
    print(subject)
# %%
