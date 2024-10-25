from utils.distance_metrics import *

from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer

from sklearn import metrics

from scipy.stats import pearsonr

import pandas as pd

import numpy as np


def fit_kmeans(data, cluster, metric, random_state=2024):

    initial_centers = kmeans_plusplus_initializer(
        data, cluster, metric=metric, random_state=random_state
    ).initialize()

    kmeans_instance = kmeans(data, initial_centers, metric=metric, itermax=200)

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

        # contigency if someone does not have one pattern
        if not np.array_equal(np.unique(sub_labels), np.unique(labels)):
            print(sub, np.unique(sub_labels))

            tmp_rates = np.zeros_like(np.unique(labels))
            tmp_rates[np.unique(sub_labels).astype(int)] = sub_rates
            sub_rates = tmp_rates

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


def estimate_pattern_distances(
    mat, metric_name, cluster_to_compare=5, pattern_to_compare=0
):
    clusters = [int(x.split("_")[-1]) for x in mat.keys() if x.startswith("cluster")]
    xshape = max(clusters) - min(clusters) + 1
    sim = np.zeros((xshape, max(clusters)))

    base_mat = mat[f"cluster_{cluster_to_compare}"][0][0][5][pattern_to_compare]

    metric = get_kmeans_metric(metric_name)

    for ii in range(min(clusters), max(clusters) + 1):
        for jj in range(len(mat[f"cluster_{ii}"][0][0][5])):
            comparison_mat = mat[f"cluster_{ii}"][0][0][5][jj]
            sim[ii - 3, jj] = metric.get_function()(base_mat, comparison_mat)

    return sim


def inter_pattern_correlation(mat, cluster):

    patterns = mat[f"cluster_{cluster}"][0][0][5]

    corr_mat = np.zeros((len(patterns), len(patterns)))

    for ii in range(len(patterns)):
        for jj in range(len(patterns)):
            corr_mat[ii, jj] = pearsonr(patterns[ii], patterns[jj])[0]

    return corr_mat, np.var(corr_mat)


def calculate_per_cluster_var(mat):

    clusters = []
    variances = []
    # calinski = []
    # silhouette = []

    for key in mat.keys():

        if key.startswith("cluster"):

            cluster = key.split("_")[-1]
            clusters.append(cluster)
            _, var = inter_pattern_correlation(mat, cluster)
            variances.append(var)

            # calinski.append(
            #     metrics.calinski_harabasz_score(
            #         X=mat["data"], labels=mat[f"cluster_{cluster}"][0][0][0][0]
            #     )

            # silhouette.append(
            #     metrics.silhouette_score(
            #         X=res["data"],
            #         labels=res[f"cluster_{cluster}"]["labels"],
            #         metric=res["metric_name"],
            #     )
            # )

    return pd.DataFrame(
        {
            "clusters": clusters,
            "variance": variances,
            # "calinski": calinski,
            # "silhouette": silhouette,
        }
    )


def get_labels_from_pycluster(data_dict, centroids):

    labels = np.zeros(data_dict["patterns"][0].shape[0])
    n_cluster = len(centroids)

    for ii in range(n_cluster):
        labels[centroids[ii]] = ii
    return labels
