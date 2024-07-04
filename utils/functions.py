def create_design_matrix(
    subject_list, run_list, conf_file, events_file, fit_events, TR, res_dir, gs
):

    import matplotlib.pyplot as plt
    import seaborn as sns

    import pandas as pd
    import numpy as np

    from scipy.special import legendre

    from nilearn.glm.first_level import compute_regressor

    df = pd.read_csv(conf_file, sep="\t")

    outliers = [x for x in df.columns if "motion_outlier" in x]

    realign_params = (
        [f"rot_{x}" for x in ["x", "y", "z"]]
        + [f"trans_{x}" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1" for x in ["x", "y", "z"]]
    )

    csfnoise = ["c_comp_cor_{:02d}".format(x) for x in range(5)]
    wmnoise = ["w_comp_cor_{:02d}".format(x) for x in range(5)]

    to_detrend = df[realign_params + csfnoise + wmnoise]
    to_detrend = to_detrend.fillna(0)
    to_detrend = (to_detrend - to_detrend.mean()) / to_detrend.std()

    # detrend
    bad_columns = np.where(df[outliers] != 0)[0]
    for col in range(to_detrend.shape[1]):

        # detrend all with line from non outliers
        colvals = to_detrend.iloc[:, col].drop(bad_columns)

        a, b = np.polyfit(np.array(range(len(colvals))), colvals, 1)
        line = a * np.array(range(len(to_detrend.iloc[:, col]))) + b
        to_detrend.iloc[:, col] = to_detrend.iloc[:, col] - line

    # demean and detrend
    const = legendre(0)(np.linspace(-1, 1, df.shape[0])[:, None])
    line = legendre(1)(np.linspace(-1, 1, df.shape[0])[:, None])

    desmat = np.c_[const, line, to_detrend.values, df[outliers].values]

    names = ["constant", "detrend"] + to_detrend.columns.values.tolist() + outliers

    if gs:
        desmat = np.c_[desmat, df["global_signal"].values]

    
    if fit_events:

        events_desmat = np.zeros(desmat.shape[0])

        events = pd.read_csv(events_file, sep="\t")
        events = events.loc[
            ~np.isin(
                events["trial_type"],
                [
                    "ONTASK",
                    "MINDWANDER",
                    "MINDBLANK",
                    "NORECALL",
                    "Alert",
                    "ExAlert",
                    "Sleepy",
                    "ExSleepy",
                ],
            )
        ]
        frame_times = np.arange(events_desmat.shape[0]) * TR

        for ii, group in events.groupby("trial_type"):
            mat = np.array(
                [group.onset, group.duration, np.ones_like(group.onset.values)]
            )

            tmp, _ = compute_regressor(
                mat, hrf_model="spm", frame_times=frame_times, min_onset=0
            )
            events_desmat = np.c_[events_desmat, tmp.flatten()]
        events_desmat = events_desmat[:, 1:]
        desmat = np.c_[events_desmat, desmat]

        f,a = plt.subplots()
        sns.heatmap(desmat,cbar=False,ax=a)
        a.set_yticks([])
        a.set_xticks(np.arange(desmat.shape[-1]))

        a.set_xticklabels(names, rotation = 80)
        a.tick_params(axis='x', labelsize=7)


    out_dir = res_dir / "desmat" / subject_list / run_list
    out_dir.mkdir(exist_ok=True, parents=True)
    out_name = (
        out_dir
        / f"{subject_list}_run-{run_list}_gs_{gs}_fit_events_{fit_events}_desmat.txt"
    )
    plot_name = (
        out_dir
        / f"{subject_list}_run-{run_list}_gs_{gs}_fit_events_{fit_events}_desmat.png"
    )

    np.savetxt(out_name, desmat)
    f, a = plt.subplots(figsize=(15, 8))

    sns.heatmap(desmat, cmap="Greys")
    f.savefig(plot_name)

    return str(out_name)


def bandpass_filter(signal, lowpass_freq, highpass_freq, TR, kind="butter", order=4):

    import numpy as np
    import nibabel as nb
    from pathlib import Path
    from nipype.utils.filemanip import split_filename, list_to_filename
    import os
    from scipy.signal import butter, sosfiltfilt

    fs = 1 / float(TR)
    out_files = []
    path, name, ext = split_filename(signal)
    out_file = os.path.join(path, name + "_bp" + ext)
    img = nb.load(signal)
    data = img.get_fdata()

    if kind == "ideal":
        timepoints = img.shape[-1]
        F = np.zeros((timepoints))
        lowidx = int(timepoints / 2) + 1
        if lowpass_freq > 0:
            lowidx = np.round(lowpass_freq / fs * timepoints)
        highidx = 0
        if highpass_freq > 0:
            highidx = np.round(highpass_freq / fs * timepoints)
        F[int(highidx) : int(lowidx)] = 1
        F = ((F + F[::-1]) > 0).astype(int)
        if np.all(F == 1):
            filtered_data = data
        else:
            filtered_data = np.real(np.fft.ifftn(np.fft.fftn(data) * F))
    elif kind == "butter":
        datac = np.concatenate(
            (np.flip(data, axis=3), data, np.flip(data, axis=3)), axis=3
        )
        nyq = fs * 0.5
        sos = butter(
            N=order,
            Wn=[highpass_freq / nyq, lowpass_freq / nyq],
            btype="bandpass",
            output="sos",
        )
        dataf = sosfiltfilt(sos, datac)
        filtered_data = dataf[:, :, :, data.shape[3] : data.shape[3] * 2]

    img_out = nb.Nifti1Image(filtered_data, img.affine, img.header)
    img_out.to_filename(out_file)
    out_files.append(out_file)
    return list_to_filename(out_files)


def roi_t_extract(
    subject_list, run_list, atlas_list, func, res_dir, atlas_file, mask, gs, fit_events
):

    import nibabel as nb
    import numpy as np
    from pathlib import Path

    mask = nb.load(mask).get_fdata()
    atlas = nb.load(atlas_file).get_fdata()
    img = nb.load(func).get_fdata()

    num_of_regions = len(np.unique(atlas)) - 1
    num_of_t = np.shape(img)[3]
    sig = np.zeros((num_of_regions, num_of_t))
    for reg in range(1, num_of_regions + 1):
        idx = np.where(atlas == reg)
        sig_tmp = np.zeros((1, num_of_t))
        for i in range(len(idx[0])):
            x = idx[0][i]
            y = idx[1][i]
            z = idx[2][i]
            sig_tmp = sig_tmp + img[x, y, z, :]
        sig_tmp = sig_tmp / len(idx[0])
        sig[reg - 1, :] = sig_tmp

    file_dir = res_dir / "roi" / f"{subject_list}"
    file_dir.mkdir(exist_ok=True, parents=True)
    file_name = (
        file_dir
        / f"Sig_file_{subject_list}_run_{run_list}_parcel_{atlas_list}_gs_{gs}_fit_events_{fit_events}.txt"
    )
    np.savetxt(file_name, sig)
    return True


def fit_first_level_glm(
    func,
    conf_file,
    events_file,
    TR,
    fit_events=False,
    gs=False,
):

    import pandas as pd
    import numpy as np
    from pathlib import Path

    from scipy.special import legendre

    import nibabel as nb

    from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix

    df = pd.read_csv(conf_file, sep="\t")

    outliers = [x for x in df.columns if "motion_outlier" in x]

    realign_params = (
        [f"rot_{x}" for x in ["x", "y", "z"]]
        + [f"trans_{x}" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1" for x in ["x", "y", "z"]]
    )

    csfnoise = ["c_comp_cor_{:02d}".format(x) for x in range(5)]
    wmnoise = ["w_comp_cor_{:02d}".format(x) for x in range(5)]

    to_detrend = df[realign_params + csfnoise + wmnoise]
    to_detrend = to_detrend.fillna(0)
    # standardize BUT TRY WITH COMMENT OUT
    # to_norm = to_norm.fillna(0)
    # df_norm = (to_norm - to_norm.mean()) / to_norm.std()

    # detrend
    bad_columns = np.where(df[outliers] != 0)[0]
    for col in range(to_detrend.shape[1]):

        # detrend all with line from non outliers
        colvals = to_detrend.iloc[:, col].drop(bad_columns)

        a, b = np.polyfit(np.array(range(len(colvals))), colvals, 1)
        line = a * np.array(range(len(to_detrend.iloc[:, col]))) + b
        to_detrend.iloc[:, col] = to_detrend.iloc[:, col] - line

    # demean and detrend
    df_detrend = pd.DataFrame(
        {
            "detrend_line": legendre(1)(
                np.linspace(-1, 1, df.shape[0])[:, None]
            ).flatten(),
        }
    )

    confounds = pd.concat([df_detrend, to_detrend, df[outliers]], axis=1)

    if gs:
        confounds["global_signal"] = df["global_signal"]

    events = pd.read_csv(events_file, sep="\t")
    events = events.loc[
        ~np.isin(
            events["trial_type"],
            [
                "ONTASK",
                "MINDWANDER",
                "MINDBLANK",
                "NORECALL",
                "Alert",
                "ExAlert",
                "Sleepy",
                "ExSleepy",
            ],
        )
    ]

    if not fit_events:
        events = None

    frame_times = np.arange(confounds.shape[0]) * TR
    desmat = make_first_level_design_matrix(
        frame_times=frame_times, events=events, add_regs=confounds, drift_model=None
    )

    fmri_glm = FirstLevelModel(
        mask_img=None,
        minimize_memory=False,
        drift_model=None,
        high_pass=None,
    )
    fmri_glm = fmri_glm.fit(func, design_matrices=desmat)

    sub = func.split("/")[-3]
    run = func.split("/")[-1].split("_")[2]

    out_dir = Path(f"/data/project/mb_monash/bids/derivatives/first_level/{sub}/{run}")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_name = (
        out_dir / f"{sub}_{run}_fit_events_{fit_events}_gs_{gs}_glm_residuals.nii.gz"
    )

    nb.save(fmri_glm.residuals[0], out_name)

    return out_name


def clean_space(out_name, subject_list, run_list, atlas_list, fit_events, res_dir):

    from pathlib import Path
    import shutil

    dir_to_remove = (
        res_dir
        / "denoise_wf"
        / f"_atlas_list_{atlas_list}_fit_events_{fit_events}_run_list_{run_list}_subject_list_{subject_list}"
    )

    shutil.rmtree(dir_to_remove, ignore_errors=False, onerror=None)

    return True


def get_subject_info(events_file, conf_file, gs=False):

    import pandas as pd
    import numpy as np
    from nipype.interfaces.base import Bunch
    from scipy.special import legendre

    events = pd.read_csv(events_file, sep="\t")
    events = events.loc[
        ~np.isin(
            events["trial_type"],
            [
                "ONTASK",
                "MINDWANDER",
                "MINDBLANK",
                "NORECALL",
                "Alert",
                "ExAlert",
                "Sleepy",
                "ExSleepy",
            ],
        )
    ]
    conditions = []
    onsets = []
    durations = []
    for group in events.groupby("trial_type"):
        conditions.append(group[0])
        onsets.append(
            list(group[1].onset)
        )  # subtracting 10s due to removing of 4 dummy scans
        durations.append(group[1].duration.tolist())

    df = pd.read_csv(conf_file, sep="\t")

    outliers = [x for x in df.columns if "motion_outlier" in x]

    realign_params = (
        [f"rot_{x}" for x in ["x", "y", "z"]]
        + [f"trans_{x}" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1" for x in ["x", "y", "z"]]
    )

    csfnoise = ["c_comp_cor_{:02d}".format(x) for x in range(5)]
    wmnoise = ["w_comp_cor_{:02d}".format(x) for x in range(5)]

    # standardize
    to_norm = df[realign_params + csfnoise + wmnoise]
    to_norm = to_norm.fillna(0)
    df_norm = (to_norm - to_norm.mean()) / to_norm.std()

    # detrend
    for col in range(df_norm.shape[1]):

        colvals = df_norm.iloc[:, col]

        a, b = np.polyfit(np.array(range(len(colvals))), colvals, 1)
        line = a * np.array(range(len(colvals))) + b
        df_norm.iloc[:, col] = df_norm.iloc[:, col] - line

    # demean and detrend
    df_detrend = pd.DataFrame(
        {
            "detrend_line": legendre(1)(
                np.linspace(-1, 1, df.shape[0])[:, None]
            ).flatten(),
        }
    )

    confounds = pd.concat([df_detrend, df_norm, df[outliers]], axis=1)

    if gs:
        confounds["global_signal"] = df["global_signal"]

    subject_info = Bunch(
        conditions=conditions,
        onsets=onsets,
        durations=durations,
        # amplitudes=None,
        # tmod=None,
        # pmod=None,
        # regressor_names=confounds.columns.to_list(),
        regressors=confounds.values,
    )
    return subject_info


def str2bool(value):

    import argparse

    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif value.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")
