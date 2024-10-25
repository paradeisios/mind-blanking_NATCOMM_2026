from utils.portrait_divergence import *

import numpy as np
import networkx as nx

from pyclustering.utils.metric import distance_metric, type_metric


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


def portrait_divergence_from_vectors(A, B):

    G_A = nx.from_numpy_array(vector_to_matrix(A))
    G_B = nx.from_numpy_array(vector_to_matrix(B))

    return portrait_divergence(G_A, G_B)


def vector_to_matrix(A, parcel=100):

    idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
    patts = np.zeros((parcel, parcel))
    patts[idx] = A
    patts = patts + patts.T

    return patts


def get_kmeans_metric(metric_name, optimal=True):

    metrics = {
        "euclidean": (
            type_metric.EUCLIDEAN_SQUARE if optimal else squared_euclidean_distance
        ),
        "manhattan": type_metric.MANHATTAN if optimal else manhattan_distance,
        "cosine": cosine_distance,
        "portrait": portrait_divergence_from_vectors,
        "cosine_similarity": cosine_similarity,
    }

    # Determine metric type (direct or user-defined) based on existence of function
    selected_metric = metrics.get(metric_name)
    if selected_metric is None:
        raise ValueError(f"Unknown metric name: {metric_name}")

    if isinstance(selected_metric, type_metric):
        return distance_metric(selected_metric)
    else:
        return distance_metric(type_metric.USER_DEFINED, func=selected_metric)
