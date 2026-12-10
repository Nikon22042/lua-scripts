# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 18:16:30 2026

@author: CDaup
"""

import numpy as np
from scipy.signal import find_peaks


def detect_peaks(frequencies, magnitudes, min_height_ratio=0.1, min_distance_bins=5):
    """
    Detect strong peaks in an FFT magnitude spectrum.

    Parameters:
        frequencies (numpy array): Frequency bins in Hz
        magnitudes (numpy array): Magnitude values
        min_height_ratio (float): Minimum peak height as a fraction of max magnitude
        min_distance_bins (int): Minimum distance between peaks in FFT bins

    Returns:
        peak_frequencies (numpy array): Frequencies of detected peaks
        peak_magnitudes (numpy array): Magnitudes of detected peaks
    """

    if len(magnitudes) == 0:
        return np.array([]), np.array([])

    max_magnitude = np.max(magnitudes)

    if max_magnitude == 0:
        return np.array([]), np.array([])

    min_height = max_magnitude * min_height_ratio

    peak_indices, _ = find_peaks(
        magnitudes,
        height=min_height,
        distance=min_distance_bins
    )

    peak_frequencies = frequencies[peak_indices]
    peak_magnitudes = magnitudes[peak_indices]

    return peak_frequencies, peak_magnitudes