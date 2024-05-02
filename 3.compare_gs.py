#%%
import pandas as pd
import numpy as np

from pathlib import Path

#%%
conf_dir = Path("/data/project/mb_monash/bids/derivatives/roi")
event_dir = Path("/data/project/mb_monash/bids/")

lags = [0,1,2,3]
TR = 1.56

lag = 1
# %%
subject_list = [
    x.name for x in conf_dir.glob("*") if x.name.startswith("sub")
]

TR = 1.56
# %%
dfs = []

for sub in subject_list:
    for run in range(1,5):

        if sub == "sub-214" and run == 4:
            continue
        conf_file = list((conf_dir/sub).glob(f"*run*{run}*txt"))[0]
        event_file =  list((event_dir/sub/"func").glob(f"*_run-0{run}_events.tsv"))[0]


        gs = np.genfromtxt(conf_file).mean(0)
        events = pd.read_csv(event_file,sep="\t")
        events = events.query("Type.str.contains('State')")

        events["Onset"] = np.floor((events["Onset"] / TR)).astype(int)
        events["Duration"] = np.floor((events["Duration"] / TR)).astype(int)


        event_array = np.repeat("-1",gs.shape).astype(object)

        for ii,row in events.iterrows():
            onset = row["Onset"] + lag
            event_array[onset:onset+4] = row["Type"].split("_")[0] + f"_{ii}"

        gs_df = pd.DataFrame({"gs":gs,"ev":event_array})
        gs_df = gs_df.query("ev != '-1'")

        print(gs_df)

        res = gs_df.groupby('ev').agg(
                    amp = ('gs', lambda x: np.abs(x).mean()),
                    std = ('gs', lambda x: np.std(x))
        )
        res = res.reset_index()

        res["ev"] = res["ev"].str.split("_",expand=True)[0]

        res["sub"] = sub
        res["run"] = run
        dfs.append(res)

df = pd.concat(dfs)
df = df.replace({"ev":{"NORECALL":"MINDBLANK"}})

#%%
import statsmodels.formula.api as smf
md = smf.mixedlm("std ~ ev", df, groups=df["run"])
mdf = md.fit(method=["lbfgs"])
print(mdf.summary())

df.to_csv("/home/boulakispar/Desktop/res.csv")
# %%
times = Path("/data/project/mb_monash/raw/TimingforfMRI/").glob("*/*/*ProbeBlock*")


for time in times:
    onsets = []
    durations = []
    trial_type = []
    sub = time.parts[-3].replace("s","sub-")
    run = time.parts[-2].replace("Block","0")

    df = pd.read_csv(time)
    df = df.replace({"ProbeRes1":{1:"on",2:"mw",3:"mb",4:"na"}})

    for _,row in df.iterrows():
        onsets.append(row["ProbeOnset"])
        durations.append(4*TR)
        trial_type.append(row["ProbeRes1"])

    tmp = pd.DataFrame({"onset":onsets,"duration":durations,"trial_type":trial_type})

    outname = event_dir / sub / "func" / f"{sub}_task-gonogo_run-{run}_events.tsv"

    tmp.to_csv(outname,sep="\t",index=None)
# %%
