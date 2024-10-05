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


def get_kmeans_metric(metric_name):

    if metric_name == "euclidean":
        metric = distance_metric(type_metric.USER_DEFINED, func=euclidean_distance)
    elif metric_name == "manhattan":
        metric = distance_metric(type_metric.USER_DEFINED, func=manhattan_distance)
    elif metric_name == "cosine":
        metric = distance_metric(type_metric.USER_DEFINED, func=cosine_distance)
    elif metric_name == "portrait":
        metric = distance_metric(
            type_metric.USER_DEFINED, func=portrait_divergence_from_vectors
        )
    elif metric_name == "cosine_similarity":
        metric = distance_metric(
            type_metric.USER_DEFINED, func=cosine_similarity
        )

    return metric
