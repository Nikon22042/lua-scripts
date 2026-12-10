# -*- coding: utf-8 -*-
import sounddevice as sd
import time


class AudioPlayer:
    def __init__(self, audio, sample_rate):
        self.audio = audio
        self.sample_rate = sample_rate
        self.start_time = None
        self.is_playing = False

    def play(self):
        print("Playing audio...")
        sd.play(self.audio, self.sample_rate)
        self.start_time = time.time()
        self.is_playing = True

    def stop(self):
        sd.stop()
        self.is_playing = False
        print("Playback stopped.")

    def get_playback_time(self):
        if self.is_playing and self.start_time is not None:
            return time.time() - self.start_time
        return 0.0