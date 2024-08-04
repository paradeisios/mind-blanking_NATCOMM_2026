import numpy as np

from pyclustering.utils.metric import distance_metric, type_metric


def euclidean_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    return np.linalg.norm(A - B, ord=2)


def cosine_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    similarity = np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B))
    return 1 - similarity


def manhattan_distance(A, B):
    if isinstance(A, list):
        A = np.array(A)
    if isinstance(B, list):
        B = np.array(B)
    return np.sum(np.abs(A - B))


def get_kmeans_metric(metric_name):

    if metric_name == "euclidean":
        metric = distance_metric(type_metric.USER_DEFINED, func=euclidean_distance)
    elif metric_name == "manhattan":
        metric = distance_metric(type_metric.USER_DEFINED, func=manhattan_distance)
    elif metric_name == "cosine":
        metric = distance_metric(type_metric.USER_DEFINED, func=cosine_distance)

    return metric
