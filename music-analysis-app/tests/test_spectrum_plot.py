import sys
import os
import matplotlib.pyplot as plt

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

plt.figure(figsize=(12, 6))
plt.plot(frequencies, magnitudes, label="FFT Spectrum")
plt.scatter(peak_freqs, peak_mags, label="Detected Peaks")

for match in harmonic_matches:
    harmonic_number, target_freq, matched_freq, matched_mag = match
    plt.axvline(matched_freq, linestyle="--", alpha=0.7)
    plt.text(
        matched_freq,
        matched_mag,
        f"H{harmonic_number}",
        rotation=90,
        verticalalignment="bottom"
    )

plt.xlim(0, 3000)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Spectrum with Detected Peaks and Harmonics")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()