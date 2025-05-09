#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-02-23
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging


# %%
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio


def vector_to_matrix(vector, parcel, subcortical=32):

    n_roi = parcel + subcortical

    indx = np.tril_indices(n_roi, k=-1)
    matrix = np.zeros((n_roi, n_roi))
    matrix[indx] = vector
    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 1)

    return matrix


def matrix_to_vector(matrix, parcel, subcortical=32):

    n_roi = parcel + subcortical
    indx = np.tril_indices(n_roi, k=-1)

    return matrix[indx]


def reorder_patterns_by_metastability(centers, labels):

    centers = np.array(centers)
    stability_order = centers.std(axis=1)
    sorted_order = np.argsort(-stability_order)
    new_centers = centers[sorted_order]
    new_labels = [np.argwhere(sorted_order == x)[0][0] for x in labels]

    return new_centers, new_labels


def load_network_order_file(atlas_dir, parcel, network_order):

    atlas_desc_fname = (
        atlas_dir
        / f"Schaefer2018_{parcel}Parcels_7Networks_order_Tian_Subcortex_S2_label.txt"
    )
    atlas_df = pd.read_csv(atlas_desc_fname, header=None, names=["ROI"])
    roi_df = atlas_df.iloc[0::2]  # extract only prime

    belongs = []

    for roi in roi_df["ROI"]:

        if roi.startswith("7Networks"):
            belongs.append(list(set(roi.split("_")) & set(network_order))[0])
        else:
            belongs.append("Subcort")

    roi_df = roi_df.assign(belongs=belongs).reset_index()

    return roi_df


# %%
def IPVC(mat):

    n_clusters = mat["centers"].shape[0]

    res = np.zeros((n_clusters, n_clusters))

    for ii in range(n_clusters):
        for jj in range(n_clusters):
            res[ii, jj] = np.corrcoef(mat["centers"][ii], mat["centers"][jj])[1, 0]

    return res, np.var(res)


# %%
def manhattan_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    return np.sum(np.abs(A - B))


def euclidean_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    return np.linalg.norm(A - B, ord=2)


def squared_euclidean_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)

    return np.sum((A - B) ** 2)


def cosine_similarity(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    similarity = np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B))
    return similarity


def cosine_distance(A, B):
    return 1 - cosine_similarity(A, B)


# %%
def estimate_distance(k_clusters, k, center_vals, metric):
    if metric == "manhattan":
        distance_func = manhattan_distance
    elif metric == "euclidean":
        distance_func = squared_euclidean_distance
    elif metric == "cosine":
        distance_func = cosine_distance
    else:
        raise ValueError(
            "You chose something that is not in ['manhattan','euclidean','cosine']"
        )

    base_pat = center_vals[k_clusters - 3][k - 1]

    distance_arr = np.zeros((6, 8))

    for ii in range(len(center_vals)):
        for jj in range(len(center_vals[ii])):
            print(ii, jj)
            distance_arr[ii, jj] = distance_func(base_pat, center_vals[ii][jj])

    return distance_arr


# %%


def get_network_labels_and_coords(mat, network_abbrv):
    curr = 0
    net_names = []
    net_pos = []
    for network in mat["net_order"]:
        net_names.append(network_abbrv[network])
        net_pos.append(len(mat["net_order"][network]) // 2 + curr)
        curr += len(mat["net_order"][network])

    return net_names, net_pos


def reorder_cut_coords(cut_coords, atlas_order, network_order):

    new_order = {}
    for network in network_order:
        net_indx = atlas_order.query("name.str.contains(@network)")["index"].values -1
        new_order[network] = net_indx

    new_order_indx = np.concatenate(list(new_order.values()))
    new_cut_coords = cut_coords[new_order_indx]

    return new_cut_coords

def get_kmeans_metric(metric_name, return_function=False):

    if metric_name == "euclidean":

        return squared_euclidean_distance
    elif metric_name == "manhattan":

        return manhattan_distance

    elif metric_name == "cosine":

        return cosine_distance

    else:

        print("Wrong name")


def ordering():
    networks = [
        "Default",
        "DorsAttn",
        "SalVentAttn",
        "Cont",
        "Limbic",
        "SomMot",
        "Vis",
        "Subcort",
    ]
    plot_names = ["DN", "DA", "VA", "CN", "LM", "SM", "VS", "SC"]

    return networks, plot_names


def reorder_patterns(patts, order):

    networks, plot_names = ordering()

    # fix ordering
    new_order = []
    inds = {}
    curr = 0
    lims = {}
    for network in networks:
        new = order["name"].loc[order["name"].str.contains(network)].index.values
        new_order.append(new)
        inds[network] = int(len(new) / 2) + curr
        lims[network] = [curr, len(new) + curr]
        curr += len(new)
    new_order = np.concatenate(new_order)
    new_patt = patts[new_order, :][:, new_order]

    return new_patt, lims, inds, plot_names
