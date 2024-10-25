from pathlib import Path

bids_dir = Path("/data/project/mb_monash/bids/")
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]

for sub in subject_list:
    print(sub)
