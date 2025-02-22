#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2019-02-19
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nibabel as nb
from nilearn.glm.first_level import compute_regressor
from scipy.special import legendre
from scipy.signal import detrend


# %%
def create_design_matrix(
    fname_template,
    confounds_file,
    denoise_dir,
    TR,
    remove_first,
    remove_gs,
    remove_task,
    events_file,
):
    """
    Creates a design matrix for fMRI data analysis, incorporating confounds, motion parameters,
    and task-related regressors. Optionally removes the first few scans, global signal, and task-related
    events, and saves the final design matrix to a specified directory.

    Parameters:
    -----------
    fname_template : str
        The template for the output file name, used to generate the final design matrix file name.

    confounds_file : str
        Path to the confounds file (in .csv or .tsv format) that includes motion parameters, global signal,
        tissue noise components, and other confounds.

    denoise_dir : pathlib.Path
        Directory where the denoised files are stored and where the design matrix will be saved.

    TR : float
        The repetition time (TR) of the fMRI data, used to adjust event timings and frame times.

    remove_first : int
        The number of initial scans to remove from the analysis.

    remove_gs : bool
        If True, removes global signal regressors (e.g., global signal, its derivatives, and powers).

    remove_task : bool
        If True, task-related events are incorporated into the design matrix. If False, task regressors are excluded.

    events_file : str or None
        Path to the events file (in .csv or .tsv format) containing task events. Only used if `remove_task` is True.
        If None, task events are not included.

    Returns:
    --------
    desmat_df : pandas.DataFrame
        The resulting design matrix as a DataFrame, including confounds, realignment parameters,
        task regressors (if specified), and any additional terms (e.g., demeaned/detrended BOLD data).

    desmat_out_name : pathlib.Path
        Path to the saved design matrix file.

    Notes:
    ------
    The function also applies motion correction (realignment), detrending, and standardization to the
    confound variables, including white matter and CSF signals, if available. The final design matrix
    is saved in the `denoise_dir` under the specified file name template.
    """
    # load confounds
    confounds_df = pd.read_csv(confounds_file, sep="\t")

    # create demean and detrend terms for BOLD
    x = np.linspace(-1, 1, confounds_df.shape[0])[:, None]

    term_df = pd.DataFrame(
        {
            "demean_term": legendre(0)(x).flatten(),
            "detrend_term": legendre(1)(x).flatten(),
        }
    )

    # extract realignment parameters and detrend the first six (10.1016/j.neuroimage.2013.08.048)
    realign_params = (
        [f"rot_{x}" for x in ["x", "y", "z"]]
        + [f"trans_{x}" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"rot_{x}_power2" for x in ["x", "y", "z"]]
        + [f"trans_{x}_power2" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1_power2" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1_power2" for x in ["x", "y", "z"]]
    )

    realign_df = confounds_df[realign_params].fillna(0)
    detrended_columns = realign_df.iloc[:, :6].apply(detrend, axis=0)
    realign_df.iloc[:, :6] = detrended_columns
    standardized_realign_df = realign_df.apply(lambda x: (x - x.mean()) / x.std())

    outlier_df = confounds_df[
        [x for x in confounds_df.columns if "motion_outlier" in x]
    ]

    # extract white matter and csf confounds
    # csfnoise = ["c_comp_cor_{:02d}".format(x) for x in range(5)]
    # wmnoise = ["w_comp_cor_{:02d}".format(x) for x in range(5)]
    # tissue_params = csfnoise + wmnoise
    tissue_params = [
        "csf",
        "csf_derivative1",
        "csf_power2",
        "csf_derivative1_power2",
        "white_matter",
        "white_matter_derivative1",
        "white_matter_power2",
        "white_matter_derivative1_power2",
    ]

    if remove_gs:
        tissue_params += [
            "global_signal",
            "global_signal_derivative1",
            "global_signal_power2",
            "global_signal_derivative1_power2",
        ]

    tissue_df = confounds_df[tissue_params]
    standardized_tissue_df = tissue_df.apply(lambda x: (x - x.mean()) / x.std())

    # create dataframe
    desmat_df = pd.concat(
        [term_df, standardized_realign_df, outlier_df, standardized_tissue_df], axis=1
    )
    # remove the first scans
    desmat_df = desmat_df.iloc[remove_first:, :]

    if remove_task and (events_file != None):
        # load data
        events = pd.read_csv(events_file, sep="\t")
        # adjust timing to ensure that onsets reflect removed first scans
        events["onset"] = events["onset"] - remove_task * TR
        # remove an non-positive event onsets as they occur too early after scan removal
        events = events.query("onset > 0")
        # create an array to be use to create regressor timed at TR
        frame_times = np.arange(desmat_df.shape[0]) * TR
        # remove periods of alertness / mental states
        exclude_trials = [
            "ONTASK",
            "MINDWANDER",
            "MINDBLANK",
            "NORECALL",
            "Alert",
            "ExAlert",
            "Sleepy",
            "ExSleepy",
        ]
        events = events[~events["trial_type"].isin(exclude_trials)]

        # loop over every trial_type, create the regressor and save it
        event_dict = {}
        for regressor_name, group in events.groupby("trial_type"):
            mat = np.array(
                [group.onset, group.duration, np.ones_like(group.onset.values)]
            )
            tmp, _ = compute_regressor(
                mat, hrf_model="glover", frame_times=frame_times, min_onset=0
            )
            event_dict[regressor_name] = tmp.flatten()

        # create regressor dataframe
        task_regressor_df = pd.DataFrame(event_dict)

        # there is an index mismatch between the desmat_df, which starts counting from 3:
        # and the task regressor df, which removes indices marked as menta state / alertness level
        # this fixes this i hope ?
        desmat_df.reset_index(drop=True, inplace=True)
        task_regressor_df.reset_index(drop=True, inplace=True)

        # concatenate dataframes
        desmat_df = pd.concat([task_regressor_df, desmat_df], axis=1, ignore_index=True)

    # create storage
    desmat_out_dir = denoise_dir / "desmat"
    desmat_out_dir.mkdir(exist_ok=True, parents=True)

    # save dataframe
    desmat_out_name = (
        desmat_out_dir
        / f"{fname_template}_desc-regressGS-{remove_gs}_regressTask-{remove_task}_desmat.txt"
    )
    np.savetxt(desmat_out_name, desmat_df.values)

    return desmat_df, desmat_out_name


def bandpass_filter(signal, lowpass_freq, highpass_freq, TR):
    """
    Apply a bandpass filter to a 4D fMRI NIfTI image using a Fast Fourier Transform (FFT).

    Parameters:
    -----------
    signal : str or nibabel.nifti1.Nifti1Image
        Path to a NIfTI file or a loaded NIfTI image.
    lowpass_freq : float
        Upper cutoff frequency (Hz). Frequencies above this value will be removed.
        Use 0 to disable lowpass filtering.
    highpass_freq : float
        Lower cutoff frequency (Hz). Frequencies below this value will be removed.
        Use 0 to disable highpass filtering.
    TR : float
        Repetition time (seconds), defining the temporal resolution of the data.

    Returns:
    --------
    nibabel.nifti1.Nifti1Image
        The bandpass-filtered NIfTI image with the same affine and header as the input.

    Notes:
    ------
    - The function uses a Fourier Transform to filter frequencies outside the specified range.
    - If both `lowpass_freq` and `highpass_freq` are 0, the function returns the original data.
    - The filtering is applied along the last axis (time) of the 4D fMRI data.
    """

    # Load image if path is provided
    if isinstance(signal, nb.nifti1.Nifti1Image):
        img = signal
    else:
        img = nb.load(signal)

    data = img.get_fdata()
    timepoints = data.shape[-1]

    freqs = np.fft.rfftfreq(timepoints, d=TR)

    mask = np.ones_like(freqs, dtype=bool)
    if lowpass_freq > 0:
        mask &= freqs <= lowpass_freq
    if highpass_freq > 0:
        mask &= freqs >= highpass_freq

    data_fft = np.fft.rfft(data, axis=-1)
    data_fft[..., ~mask] = 0

    filtered_data = np.fft.irfft(data_fft, n=timepoints, axis=-1)

    img_out = nb.Nifti1Image(filtered_data, img.affine, img.header)

    return img_out


def roi_t_extract(func_img, atlas_img, zero_threshold=0.8):
    """
    Extracts the average time series for each Region of Interest (ROI) from a functional MRI (fMRI) image,
    using an anatomical atlas for ROI definition. This function will average the voxel time series within
    each ROI and discard voxels with a high proportion of zero values.

    Parameters:
    -----------
    func_img : str or nibabel.Nifti1Image
        The file path or NIfTI image object containing the functional MRI data (4D image: x, y, z, time).

    atlas_img : str or nibabel.Nifti1Image
        The file path or NIfTI image object containing the anatomical atlas (3D image) with ROI labels.

    zero_threshold : float, optional, default=0.8
        The proportion of zero values in a voxel's time series above which the voxel will be excluded
        from the ROI average (voxels with more than `zero_threshold` proportion of zeros will be ignored).

    Returns:
    --------
    roi_signal : numpy.ndarray
        A 2D array of shape (n_ROI, n_scans), where `n_ROI` is the number of regions in the atlas
        (excluding background) and `n_scans` is the number of time points in the functional data.
        Each row corresponds to the average time series of a specific ROI.

    Notes:
    ------
    - The ROI regions are defined by the unique values in the atlas image. The function assumes that
      the atlas uses integer labels for ROIs and that the background is labeled as 0.
    - Voxels that belong to an ROI but have a time series with too many zeros (greater than `zero_threshold`)
      are discarded from the average calculation for that ROI.
    - The functional image data is averaged over the voxels assigned to each ROI.
    """
    # Load func data and atlas
    if isinstance(func_img, nb.nifti1.Nifti1Image):
        func_data = func_img.get_fdata()
    else:
        func_data = nb.load(func_img).get_fdata()

    if isinstance(atlas_img, nb.nifti1.Nifti1Image):
        atlas_data = atlas_img.get_fdata()
    else:
        atlas_data = nb.load(atlas_img).get_fdata()

    # Extract number of ROI and scans
    n_ROI = np.unique(atlas_data).size - 1
    n_scans = func_data.shape[-1]

    # Create a storage for the average ROI signals
    roi_signal = np.zeros((n_ROI, n_scans))

    for ROI in range(1, n_ROI + 1):

        # Extract all the atlas indices assigned to an ROI
        indx = np.where(atlas_data == ROI)

        # Create a temporary storage to add the voxel timeseries to average them later
        # and create the ROI signal
        sig_tmp = np.zeros((1, n_scans))

        for i in range(indx[0].size):
            x = indx[0][i]
            y = indx[1][i]
            z = indx[2][i]

            voxel_timeseries = func_data[x, y, z, :]

            # If the voxel has too many zeros, discard it
            if (voxel_timeseries == 0).mean() > zero_threshold:
                pass
            else:
                sig_tmp += func_data[x, y, z, :]

        # Average the sum of the ROI timeseries
        sig_tmp = sig_tmp / indx[0].size

        # Append to storage
        roi_signal[ROI - 1, :] = sig_tmp

    return roi_signal


def plot_denoising_QA(
    subject, run, QA_dir, roi_signal, masked_img, atlas_img, regress_gs
):
    """
    Plots Quality Assurance (QA) results for fMRI denoising, comparing the denoised ROI time series
    with raw (unprocessed) ROI time series. The function generates two plots: one showing the denoised
    time series for each ROI and the other comparing the distribution of Pearson correlation coefficients
    for denoised and raw signals.

    Parameters:
    -----------
    subject : str
        The subject identifier (e.g., "sub-01").

    run : str
        The run identifier (e.g., "1").

    QA_dir : pathlib.Path
        The directory where the QA plots will be saved.

    roi_signal : numpy.ndarray
        A 2D array containing the denoised ROI time series (shape: n_ROI x n_scans).

    masked_img : str or nibabel.Nifti1Image
        The file path or NIfTI image object containing the masked functional MRI data (4D image: x, y, z, time).

    atlas_img : str or nibabel.Nifti1Image
        The file path or NIfTI image object containing the anatomical atlas (3D image) with ROI labels.

    regress_gs : bool
        Whether global signal regression was applied during denoising (True/False).

    Returns:
    --------
    None
        The function saves the QA plot as a PNG file to the specified `QA_dir`.

    Notes:
    ------
    - The function generates two plots:
      1. A plot of the denoised ROI time series.
      2. A kernel density estimate (KDE) plot comparing the distribution of Pearson correlation
         coefficients between denoised and raw signals.
    - The Pearson correlations are computed using `estimate_pearson_per_ROI` for both the denoised
      and raw signals, where the raw signals are extracted from the functional MRI data using the
      `roi_t_extract` function.
    - The output plot is saved as a PNG file named with the subject, run, and whether global signal
      regression was applied.
    """
    # Generate connectivity for roi signal
    denoised_correlations = estimate_pearson_per_ROI(roi_signal)

    # Generate connectivity for raw signal
    raw_roi_signal = roi_t_extract(masked_img, atlas_img)
    raw_correlations = estimate_pearson_per_ROI(raw_roi_signal)

    f, a = plt.subplots(1, 2, figsize=(20, 8))

    a[0].plot(roi_signal.T, linewidth=1)
    a[0].set_xlabel("Scans over time (in TR)", fontsize=16)
    a[0].set_ylabel("Denoised BOLD ROI signal", fontsize=16)
    a[0].tick_params(axis="both", labelsize=14)

    sns.kdeplot(denoised_correlations, fill=True, label="Denoised", ax=a[1])
    sns.kdeplot(raw_correlations, fill=True, label="Raw", ax=a[1])
    a[1].legend(fontsize=14)
    a[1].tick_params(axis="both", labelsize=16)
    a[1].set_xlabel("Pearson Correlations", fontsize=16)
    a[1].set_ylabel("Distrubution of Pearson Correlations", fontsize=16)

    out_dir = QA_dir / "denoise"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_name = (
        out_dir
        / f"{subject}_task-rest_run-{run}_regress_gs-{regress_gs}_desc-QA_denoising.png"
    )
    f.suptitle(f"Subject {subject}, Run {run}", fontsize=16)

    f.tight_layout()

    f.savefig(out_name, dpi=300)
    plt.close(f)


def estimate_pearson_per_ROI(roi_signal):
    """
    Computes the Pearson correlation coefficients between different Regions of Interest (ROI) signals.
    The input is a 2D matrix where each row corresponds to the time series of a particular ROI, and
    each column corresponds to a specific time point in the fMRI data.

    Parameters:
    -----------
    roi_signal : numpy.ndarray
        A 2D array of shape (n_ROI, n_scans), where `n_ROI` is the number of regions and `n_scans` is the number
        of time points. Each row represents the time series of a specific ROI.

    Returns:
    --------
    correlations : numpy.ndarray
        A 1D array containing the upper triangular Pearson correlation coefficients (excluding the diagonal)
        between the ROI signals. The length of this array is given by n_ROI * (n_ROI - 1) / 2.

    Notes:
    ------
    - The Pearson correlation coefficient is computed between pairs of ROI signals, yielding a symmetric correlation
      matrix, from which the upper triangle (excluding the diagonal) is extracted and returned.
    - The input `roi_signal` should be a 2D array where each row corresponds to the time series of a different ROI.
    """

    corr_matrix = np.corrcoef(roi_signal)
    correlations = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]

    return correlations
