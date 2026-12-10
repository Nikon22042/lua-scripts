# -*- coding: utf-8 -*-
import numpy as np


def get_fft_spectrum(audio_window, sample_rate):
    """
    Compute the FFT spectrum for one window of audio.

    Parameters:
        audio_window (numpy array): Short segment of audio
        sample_rate (int): Samples per second

    Returns:
        frequencies (numpy array): Frequency bins in Hz
        magnitudes (numpy array): Magnitude of each frequency bin
    """

    # Apply a Hann window to reduce spectral leakage
    windowed_audio = audio_window * np.hanning(len(audio_window))

    # Real FFT since audio is real-valued
    fft_result = np.fft.rfft(windowed_audio)

    # Magnitude spectrum
    magnitudes = np.abs(fft_result)

    # Frequency bins
    frequencies = np.fft.rfftfreq(len(audio_window), d=1 / sample_rate)

    return frequencies, magnitudes