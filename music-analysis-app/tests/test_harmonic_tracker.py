# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 18:21:07 2026

@author: CDaup
"""
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.fft_analyzer import get_fft_spectrum
from src.harmonic_detector import detect_peaks
from src.harmonic_tracker import find_harmonics

audio, sr = load_audio("../songs/test_song.wav")

window_size = 2048
start_sample = sr * 30
audio_window = audio[start_sample:start_sample + window_size]

frequencies, magnitudes = get_fft_spectrum(audio_window, sr)

peak_freqs, peak_mags = detect_peaks(
    frequencies,
    magnitudes,
    min_height_ratio=0.03,
    min_distance_bins=5
)

fundamental, harmonic_matches = find_harmonics(
    peak_freqs,
    peak_mags,
    tolerance_hz=25.0,
    max_harmonic=8
)

print("Estimated fundamental:", fundamental)
print("Harmonic matches:")

for match in harmonic_matches:
    harmonic_number, target_freq, matched_freq, matched_mag = match
    print(
        f"H{harmonic_number}: "
        f"target={target_freq:.2f} Hz, "
        f"matched={matched_freq:.2f} Hz, "
        f"magnitude={matched_mag:.2f}"
    )
