#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
from scipy import signal
import numpy as np
import emd


def bp_filter(sig, fmin, fmax, TR, order):
    """
    Apply a Butterworth bandpass filter to a signal.

    Parameters:
    -----------
    sig : ndarray
        2D NumPy array where each row represents a separate signal, 
        and columns represent time points.
    fmin : float
        The lower cutoff frequency of the bandpass filter (Hz).
    fmax : float
        The upper cutoff frequency of the bandpass filter (Hz).
    TR : float
        The sampling interval (time between successive samples, in seconds).
    order : int
        The order of the Butterworth filter, which determines the steepness of 
        the frequency response.

    Returns:
    --------
    filtered_signal : ndarray
        The bandpass-filtered signal with the same shape as the input signal.
    """
    fnyq = 1 / (2 * TR)
    wn = np.array([fmin / fnyq, fmax / fnyq])
    [b, a] = signal.butter(order, wn, btype="band")
    return signal.lfilter(b, a, sig, axis=1)


def adif(phi1, phi2):
    """
    Compute the absolute angular difference between two angles in radians.

    This function calculates the smallest absolute difference between two angles 
    while accounting for circular wrap-around at ±π. It is fully vectorized to 
    operate efficiently on NumPy arrays.

    Parameters:
    -----------
    phi1 : float or ndarray
        First angle (in radians). Can be a scalar or a NumPy array.
    phi2 : float or ndarray
        Second angle (in radians). Must have the same shape as `phi1`.

    Returns:
    --------
    diff : float or ndarray
        The absolute angular difference between `phi1` and `phi2`, in radians.
        The result is always in the range [0, π].
    """
    diff = np.abs(phi1 - phi2)
    return np.where(diff > np.pi, 2 * np.pi - diff, diff)


def extract_first_imf(roi):
    """
    Extract the first Intrinsic Mode Function (IMF) from a given signal using 
    Empirical Mode Decomposition (EMD).

    Parameters:
    -----------
    roi : ndarray
        Input signal (Region of Interest) to decompose. Can be a 1D or 2D NumPy array.

    Returns:
    --------
    first_imf : ndarray
        The first IMF extracted from the input signal. If extraction fails, 
        returns a zero array of the same shape as `roi`.
    """
    try:
        return emd.sift.sift(roi)[:, 0]
    except (UnboundLocalError, IndexError):
        return np.zeros_like(roi)
