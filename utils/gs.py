import numpy as np
import nibabel as nb

from scipy.stats import ttest_ind
from statsmodels.stats.multitest import fdrcorrection


def calculate_per_roi_gs(df, state1, state2):

    res_mat = np.zeros((100, 4))
    for ii in range(100):

        x = df[ii][df[100] == state1].astype(float)
        y = df[ii][df[100] == state2].astype(float)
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
    for i in range(100):
        if res_mat[i, 3] >= 0.05:
            diff_mat[i] = np.nan
            t_mat[i] = np.nan

    return res_mat, diff_mat, t_mat


def save_gs_image(
    atlas, out_dir, state1, state2, lag, which="t", diff_mat=None, t_mat=None
):

    # img = nb.load(atlas)
    # mat = img.get_fdata()
    # for i in range(mat.shape[0]):
    #     for j in range(mat.shape[1]):
    #         for k in range(mat.shape[2]):
    #             if mat[i, j, k] != 0:
    #                 if which == "diff":
    #                     if diff_mat[int(mat[i, j, k]) - 1] != np.nan:
    #                         mat[i, j, k] = diff_mat[int(mat[i, j, k]) - 1]
    #                     else:
    #                         mat[i, j, k] = 0
    #                 elif which == "t":
    #                     if t_mat[int(mat[i, j, k]) - 1] != np.nan:
    #                         print(t_mat[int(mat[i, j, k]) - 1])
    #                         mat[i, j, k] = t_mat[int(mat[i, j, k]) - 1]
    #                     else:
    #                         mat[i, j, k] = 0
    img = nb.load(atlas)
    mat = img.get_fdata()
    out = mat.copy()

    for ii in range(1,101):
        for voxel in np.argwhere(mat==ii):
            if t_mat[ii-1]!= np.nan:
                out[voxel[0],voxel[1],voxel[2]] =  t_mat[ii-1]
            else:
                out[voxel[0],voxel[1],voxel[2]] = 0

    new_img = nb.Nifti1Image(out,affine=img.affine)

    if which == "diff":
        out_name = out_dir / f"{state1}-{state2}_global_signal_norm_diff_lag_{lag}.nii"
        nb.save(new_img, out_name)
    elif which == "t":
        out_name = out_dir / f"{state1}-{state2}_global_signal_norm_t_lag_{lag}.nii"
        nb.save(new_img, out_name)
