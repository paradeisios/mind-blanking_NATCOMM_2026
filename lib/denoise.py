from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nb
from scipy.special import legendre
from scipy.signal import detrend
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns


def create_design_matrix(
    subject_list, run_list, confounds_file, desmat_dir, regress_gs=False, remove_first=5
):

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

    if regress_gs:
        tissue_params += [
            "global_signal",
            "global_signal_derivative1",
            "global_signal_power2",
            "global_signal_derivative1_power2",
        ]

    tissue_df = confounds_df[tissue_params]
    standardized_tissue_df = tissue_df.apply(lambda x: (x - x.mean()) / x.std())

    # create dataframe and remove first 5
    desmat_df = pd.concat(
        [term_df, standardized_realign_df, outlier_df, standardized_tissue_df], axis=1
    ).iloc[remove_first:, :]

    # create storage
    desmat_out_dir = desmat_dir / subject_list
    desmat_out_dir.mkdir(exist_ok=True, parents=True)

    # save dataframe
    desmat_out_name = (
        desmat_out_dir
        / f"{subject_list}_run-{run_list}_regress_gs-{regress_gs}_desmat.txt"
    )
    np.savetxt(desmat_out_name, desmat_df.values)

    # #save plot
    # desmat_out_figname = (
    #     desmat_out_dir
    #     / f"{subject_list}_run-{run_list}_regress_gs-{regress_gs}_desmat.png"
    #     )
    # f, a = plt.subplots(figsize=(10, 8))
    # sns.heatmap(desmat_df, cmap="viridis", ax=a)
    # f.savefig(desmat_out_figname)
    # plt.close(f)

    return desmat_df, desmat_out_name


def bandpass_filter(signal, lowpass_freq, highpass_freq, TR):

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

    corr_matrix = np.corrcoef(roi_signal)
    correlations = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]

    return correlations
