import sys
import os
import csv
from collections import defaultdict

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from src.audio_loader import load_audio
from src.audio_player import AudioPlayer
from src.fft_analyzer import get_fft_spectrum
from src.harmonic_detector import detect_peaks


class LiveSpectrumVisualizer:
    def __init__(self, audio=None, sample_rate=None, window_size=2048, update_interval=0.08):
        self.audio = audio
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.update_interval = update_interval

        self.player = None
        if self.audio is not None and self.sample_rate is not None:
            self.player = AudioPlayer(self.audio, self.sample_rate)

        self.loaded_file_path = None
        self.loaded_song_name = "unknown_song"

        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication(sys.argv)

        self.is_running = False
        self.music_started = False
        self.relax_active = False
        self.relax_data = []
        self.relax_session_counter = 0

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.results_dir = os.path.join(project_root, "results")
        os.makedirs(self.results_dir, exist_ok=True)
        print("Results will save to:", self.results_dir)

        self.tonal_bands = [
            ("Sub (20–60)", 20, 60),
            ("Bass (60–120)", 60, 120),
            ("LowMid (120–250)", 120, 250),
            ("Mid (250–500)", 250, 500),
            ("HighMid (500–1k)", 500, 1000),
            ("Presence (1–2k)", 1000, 2000),
            ("Treble (2–4k)", 2000, 4000),
            ("Air (4–8k)", 4000, 8000),
        ]

        # Meter behavior
        self.meter_attack = 0.50
        self.meter_release = 0.16
        self.peak_decay = 1.2

        # Headroom
        self.meter_reference = 10000.0

        self.band_x = np.arange(len(self.tonal_bands))
        self.smoothed_band_energies = np.zeros(len(self.tonal_bands), dtype=float)
        self.peak_hold_values = np.zeros(len(self.tonal_bands), dtype=float)

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)

    def _build_ui(self):
        self.win = QtWidgets.QWidget()
        self.win.setWindowTitle("Live Spectrum Analyzer + Tonal Mixer")
        self.win.resize(1200, 900)

        main_layout = QtWidgets.QVBoxLayout()
        self.win.setLayout(main_layout)

        self.plot_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.plot_widget)

        # FFT plot
        self.fft_plot = self.plot_widget.addPlot(row=0, col=0, title="FFT Spectrum")
        self.fft_plot.setLabel("left", "Magnitude")
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setXRange(0, 3000)
        self.fft_plot.setYRange(0, 250)
        self.fft_plot.showGrid(x=True, y=True)

        self.fft_curve = self.fft_plot.plot([], [], pen=pg.mkPen(width=2))
        self.peak_scatter = pg.ScatterPlotItem(size=10)
        self.fft_plot.addItem(self.peak_scatter)

        # Tonal mixer plot
        self.tonal_plot = self.plot_widget.addPlot(row=1, col=0, title="Tonal Energy Mixer")
        self.tonal_plot.setLabel("left", "Energy")
        self.tonal_plot.setLabel("bottom", "Band")
        self.tonal_plot.showGrid(x=False, y=True)
        self.tonal_plot.setXRange(-0.5, len(self.tonal_bands) - 0.5)
        self.tonal_plot.setYRange(0, 70)

        ticks = [(i, name) for i, (name, _, _) in enumerate(self.tonal_bands)]
        self.tonal_plot.getAxis("bottom").setTicks([ticks])

        self.bar_item = pg.BarGraphItem(
            x=self.band_x,
            height=self.smoothed_band_energies,
            width=0.7,
            brushes=[pg.mkBrush(0, 255, 0) for _ in self.band_x],
            pen=pg.mkPen(None)
        )
        self.tonal_plot.addItem(self.bar_item)

        self.peak_cap_scatter = pg.ScatterPlotItem(size=14, symbol="_")
        self.tonal_plot.addItem(self.peak_cap_scatter)

        # Buttons
        button_layout = QtWidgets.QHBoxLayout()
        main_layout.addLayout(button_layout)

        self.open_file_button = QtWidgets.QPushButton("Open WAV File")
        self.start_button = QtWidgets.QPushButton("Start Analyzer")
        self.stop_button = QtWidgets.QPushButton("Stop Analyzer")
        self.start_relax_button = QtWidgets.QPushButton("Start Relax")
        self.stop_relax_button = QtWidgets.QPushButton("Stop Relax")
        self.stop_music_button = QtWidgets.QPushButton("Stop Music")

        button_layout.addWidget(self.open_file_button)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.start_relax_button)
        button_layout.addWidget(self.stop_relax_button)
        button_layout.addWidget(self.stop_music_button)

        # Labels
        self.file_label = QtWidgets.QLabel("Loaded File: none")
        self.status_label = QtWidgets.QLabel("Status: Ready")
        self.relax_label = QtWidgets.QLabel("Relax Recording: OFF")
        self.frame_label = QtWidgets.QLabel("Captured Relax Frames: 0")

        main_layout.addWidget(self.file_label)
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(self.relax_label)
        main_layout.addWidget(self.frame_label)

        self.open_file_button.clicked.connect(self.open_audio_file)
        self.start_button.clicked.connect(self.start_analysis)
        self.stop_button.clicked.connect(self.stop_analysis)
        self.start_relax_button.clicked.connect(self.start_relax)
        self.stop_relax_button.clicked.connect(self.stop_relax)
        self.stop_music_button.clicked.connect(self.stop_music)

    def start(self):
        print("Opening visualizer...")
        self.win.show()
        self.app.exec()

    def sanitize_name(self, file_path):
        file_name = os.path.basename(file_path)
        base_name = os.path.splitext(file_name)[0]
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base_name)
        return safe_name.strip("_") or "unknown_song"

    def open_audio_file(self):
        if self.music_started or self.is_running:
            self.stop_music()

        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.win,
            "Select WAV File to Analyze",
            "",
            "WAV Files (*.wav);;All Files (*)"
        )

        if not file_path:
            return

        print("Selected file:", file_path)

        try:
            audio, sample_rate = load_audio(file_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self.win,
                "Load Error",
                f"Could not load file:\n{file_path}\n\nError:\n{e}"
            )
            return

        self.audio = audio
        self.sample_rate = sample_rate
        self.player = AudioPlayer(self.audio, self.sample_rate)

        self.loaded_file_path = file_path
        self.loaded_song_name = self.sanitize_name(file_path)

        self.file_label.setText(f"Loaded File: {os.path.basename(file_path)}")
        self.status_label.setText("Status: File loaded and ready")
        self.relax_label.setText("Relax Recording: OFF")
        self.frame_label.setText("Captured Relax Frames: 0")

        self.relax_active = False
        self.relax_data = []
        self.fft_curve.setData([], [])
        self.peak_scatter.setData([], [])

        self.smoothed_band_energies[:] = 0
        self.peak_hold_values[:] = 0
        self._update_tonal_bars(self.smoothed_band_energies)

    def start_analysis(self):
        if self.audio is None or self.sample_rate is None or self.player is None:
            QtWidgets.QMessageBox.information(
                self.win,
                "No File Loaded",
                "Please click 'Open WAV File' first."
            )
            return

        if not self.music_started:
            print("Starting music playback...")
            self.player.play()
            self.music_started = True

        if not self.is_running:
            print("Starting analyzer...")
            self.is_running = True
            self.timer.start(int(self.update_interval * 1000))
            self.status_label.setText("Status: Analyzer running")

    def stop_analysis(self):
        if self.is_running:
            print("Stopping analyzer...")
            self.is_running = False
            self.timer.stop()
            self.status_label.setText("Status: Analyzer stopped")

    def start_relax(self):
        if not self.music_started:
            QtWidgets.QMessageBox.information(
                self.win,
                "Analyzer Not Running",
                "Start the analyzer before starting relax capture."
            )
            return

        print("Starting relax capture...")
        self.relax_active = True
        self.relax_data = []
        self.relax_label.setText("Relax Recording: ACTIVE")
        self.frame_label.setText("Captured Relax Frames: 0")
        self.fft_curve.setPen(pg.mkPen("g", width=2))

    def stop_relax(self):
        if self.relax_active:
            print("Stopping relax capture...")
            self.relax_active = False
            self.relax_label.setText("Relax Recording: OFF")
            self.fft_curve.setPen(pg.mkPen(width=2))

            print("Captured relax frames:", len(self.relax_data))
            if len(self.relax_data) > 0:
                print("First captured relax frame:")
                print(self.relax_data[0])

                self.relax_session_counter += 1
                detailed_path, summary_path = self.save_relax_data(self.relax_session_counter)

                print("Detailed CSV saved to:", detailed_path)
                print("Summary CSV saved to:", summary_path)

                self.status_label.setText(
                    f"Status: Relax capture saved ({self.loaded_song_name}, Session {self.relax_session_counter:03d})"
                )

    def stop_music(self):
        print("Stopping music...")

        self.is_running = False
        self.relax_active = False
        self.timer.stop()

        if self.player is not None:
            self.player.stop()

        self.music_started = False

        self.status_label.setText("Status: Music stopped")
        self.relax_label.setText("Relax Recording: OFF")

        self.fft_curve.setPen(pg.mkPen(width=2))
        self.peak_scatter.setData([], [])

        self.smoothed_band_energies[:] = 0
        self.peak_hold_values[:] = 0
        self._update_tonal_bars(self.smoothed_band_energies)

        self.frame_label.setText(f"Captured Relax Frames: {len(self.relax_data)}")

    def _compute_band_energies(self, frequencies, magnitudes):
        energies = np.zeros(len(self.tonal_bands), dtype=float)

        for i, (_, low_hz, high_hz) in enumerate(self.tonal_bands):
            mask = (frequencies >= low_hz) & (frequencies < high_hz)
            if np.any(mask):
                band_sum = float(np.sum(magnitudes[mask]))
                meter_value = 100.0 * np.log10(1.0 + band_sum) / np.log10(1.0 + self.meter_reference)
                energies[i] = meter_value
            else:
                energies[i] = 0.0

        return np.clip(energies, 0, 100)

    def _smooth_meters(self, raw_energies):
        for i in range(len(raw_energies)):
            current = self.smoothed_band_energies[i]
            target = raw_energies[i]

            if target > current:
                new_value = current + self.meter_attack * (target - current)
            else:
                new_value = current + self.meter_release * (target - current)

            self.smoothed_band_energies[i] = np.clip(new_value, 0, 100)

            if self.smoothed_band_energies[i] > self.peak_hold_values[i]:
                self.peak_hold_values[i] = self.smoothed_band_energies[i]
            else:
                self.peak_hold_values[i] = max(
                    self.smoothed_band_energies[i],
                    self.peak_hold_values[i] - self.peak_decay
                )

    def _energy_to_brush(self, value):
        """
        Meter colors depend only on energy level, not relax state.
        """
        if value < 12:
            return pg.mkBrush(0, 200, 0)       # green
        elif value < 25:
            return pg.mkBrush(140, 220, 0)     # yellow-green
        elif value < 40:
            return pg.mkBrush(230, 220, 0)     # yellow
        elif value < 55:
            return pg.mkBrush(255, 140, 0)     # orange
        else:
            return pg.mkBrush(220, 0, 0)       # red

    def _update_tonal_bars(self, energies_0_to_100):
        bar_brushes = [self._energy_to_brush(v) for v in energies_0_to_100]

        self.bar_item.setOpts(
            height=energies_0_to_100,
            brushes=bar_brushes
        )

        cap_brush = pg.mkBrush(255, 215, 0) if self.relax_active else pg.mkBrush(255, 255, 255)

        self.peak_cap_scatter.setData(
            x=self.band_x,
            y=self.peak_hold_values,
            brush=cap_brush,
            pen=pg.mkPen(None)
        )

    def update_plot(self):
        if not self.is_running:
            return

        if self.audio is None or self.sample_rate is None or self.player is None:
            return

        playback_time = self.player.get_playback_time()
        start_sample = int(playback_time * self.sample_rate)
        end_sample = start_sample + self.window_size

        if end_sample >= len(self.audio):
            self.stop_music()
            return

        audio_window = self.audio[start_sample:end_sample]

        if len(audio_window) < self.window_size:
            return

        frequencies, magnitudes = get_fft_spectrum(audio_window, self.sample_rate)

        self.fft_curve.setData(frequencies, magnitudes)

        peak_freqs, peak_mags = detect_peaks(
            frequencies,
            magnitudes,
            min_height_ratio=0.03,
            min_distance_bins=5
        )

        peak_freqs, peak_mags = self.keep_top_peaks(peak_freqs, peak_mags, top_n=12)

        peak_brush = pg.mkBrush(255, 215, 0) if self.relax_active else pg.mkBrush(255, 0, 0)

        self.peak_scatter.setData(
            x=peak_freqs,
            y=peak_mags,
            brush=peak_brush,
            pen=pg.mkPen(None)
        )

        raw_band_energies = self._compute_band_energies(frequencies, magnitudes)
        self._smooth_meters(raw_band_energies)
        self._update_tonal_bars(self.smoothed_band_energies)

        if self.relax_active:
            frame_data = (
                round(playback_time, 3),
                peak_freqs.tolist(),
                peak_mags.tolist()
            )
            self.relax_data.append(frame_data)
            self.frame_label.setText(f"Captured Relax Frames: {len(self.relax_data)}")

    def keep_top_peaks(self, peak_freqs, peak_mags, top_n=12):
        if len(peak_freqs) == 0:
            return peak_freqs, peak_mags

        ranked_indices = sorted(
            range(len(peak_mags)),
            key=lambda i: peak_mags[i],
            reverse=True
        )[:top_n]

        ranked_indices = sorted(ranked_indices, key=lambda i: peak_freqs[i])

        return peak_freqs[ranked_indices], peak_mags[ranked_indices]

    def save_relax_data(self, session_number):
        base_prefix = f"{self.loaded_song_name}_relax_session_{session_number:03d}"

        detailed_path = os.path.join(
            self.results_dir,
            f"{base_prefix}_detailed.csv"
        )

        summary_path = os.path.join(
            self.results_dir,
            f"{base_prefix}_summary.csv"
        )

        with open(detailed_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["song_name", "time_seconds", "peak_rank", "frequency_hz", "magnitude"])

            for frame_time, peak_freqs, peak_mags in self.relax_data:
                for rank, (freq, mag) in enumerate(zip(peak_freqs, peak_mags), start=1):
                    writer.writerow([
                        self.loaded_song_name,
                        frame_time,
                        rank,
                        round(freq, 6),
                        round(mag, 6)
                    ])

        freq_stats = defaultdict(lambda: {"count": 0, "mag_sum": 0.0})

        for _, peak_freqs, peak_mags in self.relax_data:
            for freq, mag in zip(peak_freqs, peak_mags):
                rounded_freq = round(freq, 3)
                freq_stats[rounded_freq]["count"] += 1
                freq_stats[rounded_freq]["mag_sum"] += mag

        summary_rows = []
        for freq, stats in freq_stats.items():
            avg_mag = stats["mag_sum"] / stats["count"]
            summary_rows.append((freq, stats["count"], avg_mag))

        summary_rows.sort(key=lambda row: row[1], reverse=True)

        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["song_name", "frequency_hz", "occurrences", "avg_magnitude"])

            for freq, count, avg_mag in summary_rows:
                writer.writerow([
                    self.loaded_song_name,
                    round(freq, 6),
                    count,
                    round(avg_mag, 6)
                ])

        return detailed_path, summary_path