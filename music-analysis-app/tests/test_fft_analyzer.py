# -*- coding: utf-8 -*-
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.fft_analyzer import get_fft_spectrum

audio, sr = load_audio("../songs/test_song.wav")

# Take the first 2048 samples as a test window
window_size = 2048
audio_window = audio[:window_size]

frequencies, magnitudes = get_fft_spectrum(audio_window, sr)

print("FFT computed successfully")
print("Number of frequency bins:", len(frequencies))
print("First 10 frequencies:", frequencies[:10])
print("First 10 magnitudes:", magnitudes[:10])