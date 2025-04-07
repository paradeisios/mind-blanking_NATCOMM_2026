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

from pyclustering.utils.metric import (
    distance_metric,
    type_metric,
    euclidean_distance_square,
    manhattan_distance,
)


# %%
def load_mat_files(con_fname_list):

    data_dict = {"conn": [], "subj_id": [], "run_id": []}

    for file in con_fname_list:
        mat = sio.loadmat(file)
        data_dict["conn"].append(mat["conn"])
        data_dict["subj_id"].append([mat["subject"][0] for _ in mat["conn"]])
        data_dict["run_id"].append([mat["run"][0] for _ in mat["conn"]])

    for key in data_dict.keys():
        data_dict[key] = np.concatenate(data_dict[key], axis=0)

    return data_dict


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


def manhattan_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    return np.sum(np.abs(A - B))


def get_kmeans_metric(metric):

    if metric == "euclidean":
        distance = distance_metric(type_metric.EUCLIDEAN_SQUARE)
        function = euclidean_distance_square
        return distance, function

    elif metric == "manhattan":
        distance = distance_metric(type_metric.MANHATTAN)
        function = manhattan_distance
        return distance, function

    elif metric == "cosine":
        distance = distance_metric(
            type_metric.USER_DEFINED,
            func=cosine_distance,
        )
        function = cosine_distance
        return distance, function

    else:
        print("Undefined distance metric")
        return None, None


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
    atlas_df = pd.read_csv(atlas_desc_fname, header=None)
    roi_df = atlas_df.iloc[0::2]  # extract only prime
    roi_df.columns = ["ROI"]

    belongs = []

    for roi in roi_df["ROI"]:

        if roi.startswith("7Networks"):
            belongs.append(list(set(roi.split("_")) & set(network_order))[0])
        else:
            belongs.append("Subcort")

    roi_df = roi_df.assign(belongs=belongs).reset_index()

    return roi_df


# %%
