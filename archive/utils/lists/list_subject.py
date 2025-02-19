from pathlib import Path

bids_dir = Path("/data/project/mb_monash/bids/")
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
subject_list.remove("sub-220")
subject_list.remove("sub-222")
for sub in subject_list:
    print(sub)
