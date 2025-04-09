#!/usr/bin/env python3

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-04-08
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging


import numpy as np

from pyclustering.utils.metric import (
    distance_metric,
    type_metric,
    euclidean_distance_square,
    manhattan_distance,
)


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
