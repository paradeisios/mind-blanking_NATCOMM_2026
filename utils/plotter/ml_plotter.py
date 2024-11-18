# %%
import numpy as np
from scipy import stats


def calculate_confidence_interval(data, confidence_level=0.95):

    sample_mean = np.mean(data)
    sample_std = np.std(data, ddof=1)
    n = len(data)

    sem = sample_std / np.sqrt(n)

    z_critical = stats.norm.ppf((1 + confidence_level) / 2)

    margin_of_error = z_critical * sem

    confidence_interval = (sample_mean - margin_of_error, sample_mean + margin_of_error)

    return confidence_interval
