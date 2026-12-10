# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 18:18:05 2026

@author: CDaup
"""
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.fft_analyzer import get_fft_spectrum
from src.harmonic_detector import detect_peaks

audio, sr = load_audio("../songs/test_song.wav")

window_size = 2048

# Start 30 seconds into the song
start_sample = sr * 30
audio_window = audio[start_sample:start_sample + window_size]

frequencies, magnitudes = get_fft_spectrum(audio_window, sr)
peak_freqs, peak_mags = detect_peaks(frequencies, magnitudes)

print("Peak detection complete")
print("Number of peaks found:", len(peak_freqs))
print("First 10 peak frequencies:")
print(peak_freqs[:10])
print("First 10 peak magnitudes:")
print(peak_mags[:10])