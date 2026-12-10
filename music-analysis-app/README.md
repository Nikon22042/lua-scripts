# Music Analysis App

Real-time harmonic analysis of music. Plays a song, draws its frequency spectrum live,
marks the spectral peaks, and lets you record "relax" sessions — the peak frequencies
present while you mark a section of a song as relaxing. Session data can then be plotted
per song or combined into an overall "relax fingerprint."

## Layout

| Path | Purpose |
|---|---|
| `run_live_visualizer.py` | Entry point: PyQt window with live spectrum, peak markers, Start/Stop Relax buttons |
| `src/audio_loader.py` | Load audio with librosa |
| `src/audio_player.py` | Playback via sounddevice |
| `src/fft_analyzer.py` | FFT of 2048-sample windows |
| `src/harmonic_detector.py` | Spectral peak picking |
| `src/harmonic_tracker.py` | Fundamental guess + harmonic matching (up to 8th) |
| `src/live_visualizer.py` | The live visualizer UI and relax-session recording |
| `plot_relax_harmonics.py` | Plot one session: clusters frequencies, labels note names |
| `build_relax_fingerprint.py` | Combine all sessions into a fingerprint plot + CSV |
| `tests/` | Unit tests |

## Setup

```
pip install -r requirements.txt
python run_live_visualizer.py
```

Put audio files in `songs/` (not tracked — keep your music local). Session CSVs and plots
are written to `results/` (also not tracked).

## Known limitation

`harmonic_tracker.py` treats the lowest detected peak as the fundamental. In a full mix that
is often the bass or kick drum, so harmonic matches can be off.
