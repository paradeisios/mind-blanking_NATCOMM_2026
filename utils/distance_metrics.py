import numpy as np

# import networkx as nx

# from utils.portrait_divergence import *
from pyclustering.utils.metric import (
    distance_metric,
    type_metric,
    euclidean_distance_square,
    manhattan_distance,
)
from sklearn.metrics.pairwise import cosine_distances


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


# def portrait_divergence_from_vectors(A, B):

#     binary_A = (A > 0).astype(int)
#     binary_B = (B > 0).astype(int)

#     G_A = nx.from_numpy_array(vector_to_matrix(binary_A))
#     G_B = nx.from_numpy_array(vector_to_matrix(binary_B))

#     return portrait_divergence(G_A, G_B)


def vector_to_matrix(A, parcel=119):

    idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
    patts = np.zeros((parcel, parcel))
    patts[idx] = A
    patts = patts + patts.T

    return patts


def get_kmeans_metric(metric_name, return_function=False):

    permitted_metrics = {
        "euclidean": (euclidean_distance_square, type_metric.EUCLIDEAN_SQUARE),
        "manhattan": (manhattan_distance, type_metric.MANHATTAN),
        "cosine": (cosine_distance, type_metric.USER_DEFINED),
    }

    if metric_name not in permitted_metrics:
        raise NotImplementedError(
            f"Metric must be one of {list(permitted_metrics.keys())}"
        )

    distance_function, distance_type = permitted_metrics[metric_name]

    if return_function:
        return distance_function
    else:
        return distance_metric(
            distance_type, func=(distance_function if metric_name == "cosine" else None)
        )
