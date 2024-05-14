def filter_confound_file(confounds, res_dir, gs=False):

    import string
    import random
    import pandas as pd
    import numpy as np

    from scipy.special import legendre

    df = pd.read_csv(confounds, sep="\t")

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
    const = legendre(0)(np.linspace(-1, 1, df.shape[0])[:, None])
    line = legendre(1)(np.linspace(-1, 1, df.shape[0])[:, None])

    if gs:
        vals = np.c_[const, line, df_norm.values, df[outliers].vals, df["gs"].values]
    else:
        vals = np.c_[const, line, df_norm.values, df[outliers].values]

    letters = string.ascii_lowercase
    name = "".join(random.choice(letters) for i in range(6))
    out_name = res_dir / "tmp" / name
    out_name.mkdir(exist_ok=True, parents=True)
    np.savetxt(out_name / f"{confounds.split('_')[3]}_desmat.txt", vals)

    confound_txt = str(out_name / f"{confounds.split('_')[3]}_desmat.txt")
    return confound_txt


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


def roi_t_extract(atlas_file, func, res_dir, subject_list, mask):

    import nibabel as nb
    import numpy as np
    from pathlib import Path

    atlas_name = atlas_name = atlas_file.name.split("-")[-1].split("_")[0]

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

    print(func)
    run = int(func.split("/")[-2][-1]) + 1

    file_dir = res_dir / "roi" / f"{subject_list}"
    file_dir.mkdir(exist_ok=True, parents=True)
    file_name = file_dir / f"Sig_file_{subject_list}_run_{run}_{atlas_name}.txt"
    np.savetxt(file_name, sig)
    return file_name


def fit_first_level_glm(
    func,
    subj_space_mask,
    conf_file,
    events_file,
    hrf_model,
    TR,
    fit_events=False,
    gs=False,
):

    import pandas as pd
    import numpy as np

    from scipy.special import legendre

    from nilearn.glm.first_level import FirstLevelModel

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
    const = legendre(0)(np.linspace(-1, 1, df.shape[0])[:, None])
    line = legendre(1)(np.linspace(-1, 1, df.shape[0])[:, None])

    if gs:
        vals = np.c_[
            const, line, df_norm.values, df[outliers].vals, df["global_signal"].values
        ]
    else:
        vals = np.c_[const, line, df_norm.values, df[outliers].values]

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

    model = FirstLevelModel(t_r=TR, hrf_model=hrf_model, mask_img=subj_space_mask)

    if fit_events:
        model.fit(run_imgs=func, events=events, confounds=vals)
    else:
        model.fit(run_imgs=func, events=None, confounds=vals)
