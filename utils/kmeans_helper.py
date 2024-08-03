from utils.distance_metrics import *

from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
from pyclustering.utils.metric import distance_metric, type_metric

from scipy.stats import pearsonr

import pandas as pd

import numpy as np


def fit_kmeans(data, cluster, metric):

    initial_centers = kmeans_plusplus_initializer(
        data, cluster, metric=metric
    ).initialize()

    kmeans_instance = kmeans(data, initial_centers, metric=metric, itermax=500)

    kmeans_instance.process()

    centroids = kmeans_instance.get_clusters()
    centers = kmeans_instance.get_centers()

    labels = np.zeros(data.shape[0])

    for ii in range(cluster):
        labels[centroids[ii]] = ii

    return centroids, centers, labels


def get_participant_rates(df, labels):

    assert df.shape[0] == len(labels)

    subs = df["sub"].unique()

    dfs = []
    for sub in subs:
        sub_indx = df.loc[df["sub"] == sub].index.values
        sub_labels = np.array(labels)[sub_indx]
        sub_rates = np.unique(sub_labels, return_counts=True)[1] / np.sum(
            np.unique(sub_labels, return_counts=True)[1]
        )
        tmp = pd.DataFrame(
            {
                "sub": sub,
                "rates": sub_rates,
                "pattern": np.arange(1, np.unique(labels).shape[0] + 1),
            }
        )
        dfs.append(tmp)

    rate_df = pd.concat(dfs)

    return rate_df


def reorder_patterns_by_metastability(centers, labels):

    stability_order = np.array([np.std(centers[i]) for i in range(len(centers))])
    sorted_order = np.argsort(-stability_order)
    new_centers = [centers[ii] for ii in sorted_order]
    new_labels = [np.argwhere(sorted_order == x)[0][0] for x in labels]

    return new_centers, new_labels


def estimate_pattern_distances(res, clusters, cluster=4, pattern=0):

    sim = np.zeros((len(res), max(clusters)))

    base_mat = res[f"cluster_{cluster}"]["new_centers"][pattern]

    for ii in range(3, len(res) + 3):
        for jj in range(len(res[f"cluster_{ii}"]["new_centers"])):
            comparison_mat = res[f"cluster_{ii}"]["new_centers"][jj]
            sim[ii - 3, jj] = euclidean_distance(base_mat, comparison_mat)

    return sim


def inter_pattern_correlation(res, cluster):

    patterns = res[f"cluster_{cluster}"]["new_centers"]

    corr_mat = np.zeros((len(patterns), len(patterns)))

    for ii in range(len(patterns)):
        for jj in range(len(patterns)):
            corr_mat[ii, jj] = pearsonr(patterns[ii], patterns[jj])[0]

    return corr_mat, np.var(corr_mat)


def calculate_per_cluster_var(res):

    clusters = []
    variances = []

    for key in res.keys():
        cluster = key.split("_")[-1]
        clusters.append(cluster)
        corr, var = inter_pattern_correlation(res, cluster)
        variances.append(var)

    return pd.DataFrame({"clusters": clusters, "variance": variances})


def pattern_divergence(A, B):
    pass
