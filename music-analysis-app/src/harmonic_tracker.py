# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 18:20:31 2026

@author: CDaup
"""

import numpy as np


def find_harmonics(peak_frequencies, peak_magnitudes, tolerance_hz=25.0, max_harmonic=8):
    """
    Estimate a fundamental frequency and find matching harmonics.

    Parameters:
        peak_frequencies (numpy array): Detected peak frequencies
        peak_magnitudes (numpy array): Detected peak magnitudes
        tolerance_hz (float): Allowed deviation when matching harmonics
        max_harmonic (int): Maximum harmonic number to check

    Returns:
        fundamental (float or None): Estimated fundamental frequency
        harmonic_matches (list of tuples): (harmonic_number, target_freq, matched_freq, matched_mag)
    """

    if len(peak_frequencies) == 0:
        return None, []

    # Sort peaks by frequency
    sort_idx = np.argsort(peak_frequencies)
    peak_frequencies = peak_frequencies[sort_idx]
    peak_magnitudes = peak_magnitudes[sort_idx]

    # First simple guess: use the lowest detected peak as the candidate fundamental
    fundamental = peak_frequencies[0]

    harmonic_matches = []

    for n in range(1, max_harmonic + 1):
        target_freq = fundamental * n

        diffs = np.abs(peak_frequencies - target_freq)
        closest_idx = np.argmin(diffs)

        if diffs[closest_idx] <= tolerance_hz:
            harmonic_matches.append(
                (
                    n,
                    target_freq,
                    peak_frequencies[closest_idx],
                    peak_magnitudes[closest_idx]
                )
            )

    return fundamental, harmonic_matches