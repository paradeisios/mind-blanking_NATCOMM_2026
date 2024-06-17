import numpy as np
import pandas as pd
import nibabel as nb

from scipy.stats import ttest_ind
from statsmodels.stats.multitest import fdrcorrection


def calculate_per_roi_gs(df, state1, state2, parcel, correct=None):

    res_mat = np.zeros((parcel, 4))
    for ii in range(parcel):

        x = df[ii][df["state"] == state1].astype(float)
        y = df[ii][df["state"] == state2].astype(float)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        test = ttest_ind(x.values, y.values)
        p = test.pvalue
        t = test.statistic
        res_mat[ii, 0] = x_mean - y_mean
        res_mat[ii, 1] = t
        res_mat[ii, 2] = p
    p_cor = fdrcorrection(res_mat[:, 2])
    res_mat[:, 3] = p_cor[1]
    diff_mat = res_mat[:, 0]
    t_mat = res_mat[:, 1]
    for i in range(parcel):
        if res_mat[i, 3] >= 0.05:
            diff_mat[i] = np.nan
            t_mat[i] = np.nan

    return res_mat, diff_mat, t_mat


def save_gs_image(
    atlas,
    out_dir,
    state1,
    state2,
    lag,
    which="t",
    t_mat=None,
    parcel=None,
):

    img = nb.load(atlas)
    mat = img.get_fdata()
    out = mat.copy()

    for ii in range(1, parcel + 1):
        for voxel in np.argwhere(mat == ii):
            if t_mat[ii - 1] != np.nan:
                out[voxel[0], voxel[1], voxel[2]] = t_mat[ii - 1]
            else:
                out[voxel[0], voxel[1], voxel[2]] = 0

    new_img = nb.Nifti1Image(out, affine=img.affine)

    if which == "diff":
        out_name = (
            out_dir
            / f"{state1}-{state2}_global_signal_norm_diff_parcel_{parcel}_lag_{lag}.nii"
        )
        nb.save(new_img, out_name)
    elif which == "t":
        print("Saving tmap")
        out_name = (
            out_dir
            / f"{state1}-{state2}_global_signal_norm_t_parcel_{parcel}_lag_{lag}.nii"
        )
        nb.save(new_img, out_name)


def apply_norm_to_columns(group, parcel):
    # Exclude the grouping column from normalization
    columns_to_normalize = group.columns.drop(
        parcel
    )  # Adjust 'category' to your grouping column name
    normed_columns = group[columns_to_normalize].apply(lambda x: np.linalg.norm(x))
    return normed_columns


def compare_gs_per_roi(
    item, gs_dir, pairs, lag, parcel, atlas_file, atlas_map_file, gs, fit
):

    res_file = (
        gs_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"results_roi_{item}_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv"
    )
    df = pd.read_csv(res_file)

    for pair in pairs:

        if item == "mental":
            df_sign = df.loc[df["p.adjust"] < 0.05].query(
                "contrast.str.contains(@pair[0]) and contrast.str.contains(@pair[1])"
            )
        else:
            df_sign = df.loc[
                (df["p.adjust"] < 0.05) & (df["contrast"] == f"{pair[0]} - {pair[1]}")
            ]

        atlas_img = nb.load(atlas_file)
        mat = atlas_img.get_fdata()

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                for k in range(mat.shape[2]):
                    if mat[i, j, k] in df_sign["roi"].values:
                        roi = mat[i, j, k]
                        mat[i, j, k] = df_sign.query("roi == @roi")["estimate"]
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
