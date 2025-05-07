from utils.distance_metrics import *

from pyclustering.cluster.kmeans import kmeans
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer

from sklearn import metrics

from scipy.stats import pearsonr

import pandas as pd
import scipy.io as sio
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


def estimate_distance_from_pattern(
    kmeans_dir, parcel, gs, fit, clusters, metric, metric_func, cluster_base, origin
):

    res = np.zeros((max(clusters) - min(clusters) + 1, max(clusters)))

    base_kmeans_file = (
        kmeans_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"kmeans_metric-{metric}_cluster-{cluster_base}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
    )
    base_mat = sio.loadmat(base_kmeans_file, simplify_cells=True)
    base_patt = base_mat["sorted_centers"][origin]

    for ii in range(min(clusters), max(clusters) + 1):
        comparison_kmeans_file = (
            kmeans_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"kmeans_metric-{metric}_cluster-{ii}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
        )
        comparison_mat = sio.loadmat(comparison_kmeans_file, simplify_cells=True)
        for jj in range(comparison_mat["params"]["cluster"]):
            comparison_patt = comparison_mat["sorted_centers"][jj]
            res[ii - 3, jj] = metric_func(base_patt, comparison_patt)

    return res


def inter_pattern_correlation(mat, cluster):

    patterns = mat[f"cluster_{cluster}"][0][0][5]

    corr_mat = np.zeros((len(patterns), len(patterns)))

    for ii in range(len(patterns)):
        for jj in range(len(patterns)):
            corr_mat[ii, jj] = pearsonr(patterns[ii], patterns[jj])[0]

    return corr_mat, np.var(corr_mat)


def IPVC(kmeans_dir, parcel, gs, fit, cluster, metric):

    kmeans_file = (
        kmeans_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
    )
    mat = sio.loadmat(kmeans_file, simplify_cells=True)

    n_clusters = mat["sorted_centers"].shape[0]

    res = np.zeros((n_clusters, n_clusters))

    for ii in range(n_clusters):
        for jj in range(n_clusters):
            res[ii, jj] = np.corrcoef(
                mat["sorted_centers"][ii], mat["sorted_centers"][jj]
            )[1, 0]

    return res, np.var(res)


def estimate_IPVC_per_cluster(kmeans_dir, parcel, gs, fit, cluster, metric, clusters):
    res = {}
    for cluster in clusters:
        res[f"{cluster}"] = {}
        corr_mat, ipvc = IPVC(kmeans_dir, parcel, gs, fit, cluster, metric)
        res[f"{cluster}"]["corr_mat"] = corr_mat
        res[f"{cluster}"]["ipvc"] = ipvc
    return res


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

    labels = np.zeros(data_dict["patterns"].shape[0])
    n_cluster = len(centroids)

    for ii in range(n_cluster):
        labels[centroids[ii]] = ii
    return labels
