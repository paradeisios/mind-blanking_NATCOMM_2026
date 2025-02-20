# %%
from pathlib import Path
import shutil

# %%
bids_dir = Path("/data/project/mb_monash/bids")
rest_dir = bids_dir / "rest"


bids_subs = [x.name for x in list(bids_dir.glob("sub*"))]
rest_subs = [x.name for x in list(rest_dir.glob("sub*"))]


# %%
for rest_folder in list(rest_dir.glob("sub*")):
    subject = rest_folder.name
    print(subject)
    for file in list((rest_folder / "func").glob("*")):
        shutil.copy2(file, bids_dir / subject / "func" / file.name)
# %%
