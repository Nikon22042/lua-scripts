# -*- coding: utf-8 -*-
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.audio_player import play_audio

audio, sr = load_audio("../songs/test_song.wav")

play_audio(audio, sr)