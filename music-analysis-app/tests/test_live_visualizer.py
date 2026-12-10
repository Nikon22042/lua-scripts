import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.live_visualizer import LiveSpectrumVisualizer

audio, sr = load_audio("../songs/test_song.wav")

visualizer = LiveSpectrumVisualizer(
    audio,
    sr,
    window_size=2048,
    update_interval=0.08
)

visualizer.start()