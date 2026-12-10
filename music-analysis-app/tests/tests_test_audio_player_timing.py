# -*- coding: utf-8 -*-
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.audio_loader import load_audio
from src.audio_player import AudioPlayer

audio, sr = load_audio("../songs/test_song.wav")

player = AudioPlayer(audio, sr)
player.play()

time.sleep(5)

current_time = player.get_playback_time()
print("Playback time:", round(current_time, 2), "seconds")

player.stop()