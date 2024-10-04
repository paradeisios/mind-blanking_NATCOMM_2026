# %%
import pandas as pd
import numpy as np
from pathlib import Path
import itertools

import nibabel as nb

from tqdm import tqdm

from utils.gs_helper import *

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
roi_dir = bids_dir / "derivatives" / "roi"
lag_dir = bids_dir / "derivatives" / "analysis" / "lags"
out_dir = bids_dir / "derivatives" / "analysis" / "global_signal"
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018"

out_dir.mkdir(exist_ok=True, parents=True)

# %%
subject_list = [x.name for x in bids_dir.glob("*") if x.name.startswith("sub")]
atlas_list = [100]
lags = [0, 1, 2]

fit_events_list = [True, False]
gs_included = False

# %%
for fit_events in fit_events_list:
    pbar = tqdm(total=len(subject_list) * len(atlas_list) * len(lags) * 4)

    for lag in lags:
        for parcel in atlas_list:
            dfs = []
            for sub in subject_list:

                runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
                for run in runs:

                    # grab lag and roi files
                    lag_file = list(
                        lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
                    )[0]
                    # roi_file = list(
                    #     (roi_dir / sub).glob(
                    #         f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                    #     )
                    # )[0]
                    # gs = np.genfromtxt(roi_file).mean(0)
                    roi_file = list(
                        (bids_dir / "derivatives" / "fmriprep" / sub / "func").glob(
                            f"{sub}_task-gonogo_run-0{run}_desc-confounds_timeseries.tsv"
                        )
                    )[0]
                    gs = pd.read_csv(roi_file, sep="\t")["global_signal"].values
                    events = pd.read_csv(lag_file).values.reshape(-1)

                    gs_df = pd.DataFrame({"gs": gs, "report": events})
                    gs_df = gs_df.query("report != '-1'")

                    res = gs_df.groupby("report").agg(
                        gs_abs=("gs", lambda x: np.abs(x).mean()),
                        gs_std=("gs", lambda x: np.std(x)),
                        gs_norm=("gs", lambda x: np.linalg.norm(x)),
                    )

                    res = res.reset_index()
                    res["report"] = res["report"].str.split("_", expand=True)[0]
                    res["subj_ID"] = sub
                    res["run_ID"] = run
                    dfs.append(res)

                    pbar.update(1)
                    pbar.set_description(
                        f"Subject {sub}, Run {run}, Parcel {parcel}, Lag {lag}"
                    )

            df = pd.concat(dfs)
            df = df.replace({"report": {"NORECALL": "MINDBLANK"}})
            (
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
            ).mkdir(exist_ok=True, parents=True)

            df.to_csv(
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
                / f"gs_global_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}_from_whole_brain.csv",
                index=None,
            )
    pbar.close()

# %%
for fit_events in fit_events_list:

    pbar = tqdm(total=len(subject_list) * len(atlas_list) * len(lags) * 4)
    for lag in lags:
        for parcel in atlas_list:

            dfs = []
            for sub in subject_list:

                runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
                for run in runs:

                    # grab lag and roi files
                    lag_file = list(
                        lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
                    )[0]
                    roi_file = list(
                        (roi_dir / sub).glob(
                            f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                        )
                    )[0]

                    gs = np.genfromtxt(roi_file).mean(0)
                    events = pd.read_csv(lag_file).values.reshape(-1)

                    gs_df = pd.DataFrame({"gs": gs, "report": events})
                    gs_df = gs_df.query("report != '-1'")

                    res = gs_df.groupby("report").agg(
                        gs_abs=("gs", lambda x: np.abs(x).mean()),
                        gs_std=("gs", lambda x: np.std(x)),
                        gs_norm=("gs", lambda x: np.linalg.norm(x)),
                    )

                    res = res.reset_index()
                    res["report"] = res["report"].str.split("_", expand=True)[0]
                    res["subj_ID"] = sub
                    res["run_ID"] = run
                    dfs.append(res)

                    pbar.update(1)
                    pbar.set_description(
                        f"Subject {sub}, Run {run}, Parcel {parcel}, Lag {lag}"
                    )

            df = pd.concat(dfs)
            (
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
            ).mkdir(exist_ok=True, parents=True)

            df.to_csv(
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
                / f"gs_global_per_alert_lag_{lag}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.csv",
                index=None,
            )
    pbar.close()

# %%
################## EXAMINE MENTAL STATE PER ROI ##################
for fit_events in fit_events_list:
    for parcel in atlas_list:
        for lag in [0, 1, 2]:
            dfs = []
            for sub in subject_list:

                runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
                for run in runs:

                    # grab lag and roi files
                    lag_file = list(
                        lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_mental_array.csv")
                    )[0]
                    roi_file = list(
                        (roi_dir / sub).glob(
                            f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                        )
                    )[0]

                    gs = np.genfromtxt(roi_file)
                    events = pd.read_csv(lag_file).values.reshape(-1)

                    tmp = pd.DataFrame(np.c_[gs.T, events])
                    dfs.append(tmp)

            true_parcel = parcel + 0  # set to 19 with subcortical
            df = pd.concat(dfs)
            df = df.loc[df[true_parcel] != "-1"]
            df = (
                df.groupby(true_parcel)
                .apply(apply_norm_to_columns, parcel=true_parcel)
                .reset_index()
            )
            df[["state", "sub", "run", "lag", "id"]] = df[true_parcel].str.split(
                "_", expand=True
            )

            df = df.replace({"state": {"NORECALL": "MINDBLANK"}})

            (
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
            ).mkdir(exist_ok=True, parents=True)

            df.to_csv(
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
                / f"gs_roi_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.csv",
                index=None,
            )

# %%
for fit_events in fit_events_list:
    for parcel in atlas_list:
        for lag in lags:
            dfs = []
            for sub in subject_list:

                runs = [1, 2, 3, 4, 22] if sub == "sub-207" else range(1, 5)
                for run in runs:

                    # grab lag and roi files
                    lag_file = list(
                        lag_dir.glob(f"{sub}_run-0{run}_lag_{lag}_alert_array.csv")
                    )[0]
                    roi_file = list(
                        (roi_dir / sub).glob(
                            f"Sig_file_{sub}_run_0{run}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.txt"
                        )
                    )[0]

                    gs = np.genfromtxt(roi_file)
                    events = pd.read_csv(lag_file).values.reshape(-1)

                    tmp = pd.DataFrame(np.c_[gs.T, events])
                    dfs.append(tmp)

            true_parcel = parcel + 0  # subcortical to 19
            df = pd.concat(dfs)
            df = df.loc[df[true_parcel] != "-1"]
            df = (
                df.groupby(true_parcel)
                .apply(apply_norm_to_columns, parcel=true_parcel)
                .reset_index()
            )
            df[["state", "sub", "run", "lag", "id"]] = df[true_parcel].str.split(
                "_", expand=True
            )

            df = df.replace(
                {"state": {"ExAlert": "Alert"}, "state": {"ExSleepy", "Sleepy"}}
            )

            (
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
            ).mkdir(exist_ok=True, parents=True)

            df.to_csv(
                out_dir
                / f"parcel_{parcel}"
                / f"gs_{gs_included}"
                / f"fit_events_{fit_events}"
                / f"lag_{lag}"
                / f"gs_roi_per_alert_lag_{lag}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.csv",
                index=None,
            )


# %%
# THIS ANALYSIS SHOULD ONLY BE PERFORMED AFTER YOU HAVE RUN 4.compare_gs_stats.ipynb

to_analyze = ["mental", "alert"]

for gs in [False]:
    for fit in [True, False]:
        for item in to_analyze:
            for parcel in atlas_list:
                for lag in lags:
                    assert (
                        out_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"lag_{lag}"
                        / f"gs_roi_per_alert_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
                    ).exists()
# %%
mental_pairs = [
    ["MINDBLANK", "MINDWANDER"],
    ["MINDBLANK", "ONTASK"],
    ["MINDWANDER", "ONTASK"],
]

alert_pairs = [
    ["Alert", "Sleepy"],
]


# atlas_file = (
#     atlas_dir
#     / "with_subcortical"
#     / f"tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-{parcel}Parcels7Networks19Subcortical_dseg.nii.gz"
# )
# atlas_map_file = (
#     atlas_dir
#     / "with_subcortical"
#     / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks19Subcortical_dseg.tsv"
# )

atlas_file = (
    atlas_dir
    / "without_subcortical"
    / f"tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.nii.gz"
)
atlas_map_file = (
    atlas_dir
    / "without_subcortical"
    / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
)


gs_dir = out_dir
for gs in [False]:
    for fit in [True, False]:
        for item, pairs in zip(to_analyze, [mental_pairs, alert_pairs]):
            for parcel in atlas_list:
                for lag in [0, 1, 2]:
                    print(fit, item, parcel, lag)
                    res_file = (
                        gs_dir
                        / f"parcel_{parcel}"
                        / f"gs_{gs}"
                        / f"fit_events_{fit}"
                        / f"results_roi_{item}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
                    )
                    df = pd.read_csv(res_file)

                    for pair in pairs:
                        print(pair)
                        if item == "mental":
                            df_sign = df.loc[df["p.adjust"] < 0.05].query(
                                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
                            )
                        else:
                            df_sign = df.loc[
                                (df["p.adjust"] < 0.05)
                                & (df["contrast"] == f"{pair[0]} - {pair[1]}")
                            ]

                        atlas_img = nb.load(atlas_file)
                        mat = atlas_img.get_fdata()

                        for i in range(mat.shape[0]):
                            for j in range(mat.shape[1]):
                                for k in range(mat.shape[2]):
                                    if mat[i, j, k] in df_sign["roi"].values:
                                        roi = mat[i, j, k]
                                        mat[i, j, k] = df_sign.query("roi == @roi")[
                                            "estimate"
                                        ]
                                    else:
                                        mat[i, j, k] = 0
                        new_img = nb.Nifti1Image(np.array(mat), affine=atlas_img.affine)
                        out_name = (
                            gs_dir
                            / f"parcel_{parcel}"
                            / f"gs_{gs}"
                            / f"fit_events_{fit}"
                            / f"lag_{lag}"
                            / f"{pair[0]}-{pair[1]}_gs_per_roi_{item}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.nii.gz"
                        )
                        nb.save(new_img, out_name)

                        df_map = pd.read_csv(atlas_map_file, sep="\t")
                        mapper = {x: y for x, y in zip(df_map["index"], df_map["name"])}
                        df_sign = df_sign.replace({"roi": mapper})
                        df_sign = df_sign[
                            [
                                "contrast",
                                "roi",
                                "p.adjust",
                                "estimate",
                                "asymp.LCL",
                                "asymp.UCL",
                                "lag",
                                "parcel",
                            ]
                        ]
                        out_name = (
                            gs_dir
                            / f"parcel_{parcel}"
                            / f"gs_{gs}"
                            / f"fit_events_{fit}"
                            / f"lag_{lag}"
                            / f"{pair[0]}-{pair[1]}_gs_per_roi_{item}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
                        )
                        df_sign.to_csv(out_name, index=None)

# %%
