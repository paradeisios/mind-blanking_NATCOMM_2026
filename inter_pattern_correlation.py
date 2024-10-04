import numpy as np
from scipy.stats import pearsonr


def inter_pattern_correlation(kmeans_fitted_object):
    """Extracts inter-pattern correlation matrix from kmeans fitted object

    Parameters
    ----------

    kmeans_fitted_object : Kmeans object
        A kmeans fitted object that includes cluster centers

    Returns
    -------

    corr_mat : ndarray of shape (n_clusters, n_clusters)
        The correlation matrix of each centroid center

    corr_mat_variance : float
        Inter-pattern correlation variance
    """
    patterns = kmeans_fitted_object.cluster_centers_
    corr_mat = np.zeros((len(patterns), len(patterns)))

    for ii in range(len(patterns)):
        for jj in range(len(patterns)):
            corr_mat[ii, jj] = pearsonr(patterns[ii], patterns[jj])[0]

    return corr_mat, np.var(corr_mat)
