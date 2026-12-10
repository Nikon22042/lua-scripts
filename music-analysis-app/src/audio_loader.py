import librosa


def load_audio(file_path):

    print("Loading audio file...")

    audio, sample_rate = librosa.load(file_path, sr=None, mono=True)

    duration = len(audio) / sample_rate

    print("Audio loaded successfully")
    print("Sample Rate:", sample_rate)
    print("Audio Samples:", len(audio))
    print("Duration:", round(duration, 2), "seconds")

    return audio, sample_rate