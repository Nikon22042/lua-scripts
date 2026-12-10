import os
import math
import pandas as pd
import matplotlib.pyplot as plt
from PyQt5 import QtWidgets


def choose_summary_csv():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
        None,
        "Select Relax Summary CSV",
        "results",
        "CSV Files (*.csv);;All Files (*)"
    )

    return file_path


def frequency_to_note_name(freq):
    if freq <= 0:
        return "N/A"

    note_names = ["C", "C#", "D", "D#", "E", "F",
                  "F#", "G", "G#", "A", "A#", "B"]

    midi = round(69 + 12 * math.log2(freq / 440.0))
    note_index = midi % 12
    octave = (midi // 12) - 1

    return f"{note_names[note_index]}{octave}"


def group_nearby_frequencies(df, tolerance_hz=15.0):
    """
    Group nearby frequencies into a single representative bucket.
    Useful because FFT bins often produce slightly different nearby frequencies.
    """
    if df.empty:
        return df

    df_sorted = df.sort_values("frequency_hz").reset_index(drop=True)

    grouped_rows = []
    current_group = [df_sorted.iloc[0]]

    for i in range(1, len(df_sorted)):
        row = df_sorted.iloc[i]
        prev_freq = current_group[-1]["frequency_hz"]

        if abs(row["frequency_hz"] - prev_freq) <= tolerance_hz:
            current_group.append(row)
        else:
            grouped_rows.append(summarize_group(current_group))
            current_group = [row]

    grouped_rows.append(summarize_group(current_group))

    return pd.DataFrame(grouped_rows)


def summarize_group(group_rows):
    total_occurrences = sum(row["occurrences"] for row in group_rows)

    weighted_freq_sum = sum(row["frequency_hz"] * row["occurrences"] for row in group_rows)
    grouped_freq = weighted_freq_sum / total_occurrences

    weighted_mag_sum = sum(row["avg_magnitude"] * row["occurrences"] for row in group_rows)
    grouped_avg_mag = weighted_mag_sum / total_occurrences

    song_name = group_rows[0]["song_name"] if "song_name" in group_rows[0] else "unknown_song"

    return {
        "song_name": song_name,
        "frequency_hz": grouped_freq,
        "occurrences": total_occurrences,
        "avg_magnitude": grouped_avg_mag
    }


def find_harmonic_series(frequencies, tolerance_ratio=0.05, max_harmonic=8):
    if not frequencies:
        return None, []

    sorted_freqs = sorted(frequencies)
    fundamental = sorted_freqs[0]
    matches = []

    for harmonic_number in range(1, max_harmonic + 1):
        expected_freq = fundamental * harmonic_number

        best_match = None
        best_error = None

        for freq in sorted_freqs:
            error_ratio = abs(freq - expected_freq) / expected_freq

            if error_ratio <= tolerance_ratio:
                if best_error is None or error_ratio < best_error:
                    best_match = freq
                    best_error = error_ratio

        if best_match is not None:
            matches.append((harmonic_number, expected_freq, best_match))

    return fundamental, matches


def plot_relax_harmonics(csv_path, top_n=15, tolerance_hz=15.0, save_plot=True, show_plot=True):
    if not os.path.exists(csv_path):
        print("CSV file not found:")
        print(csv_path)
        return

    df = pd.read_csv(csv_path)

    if df.empty:
        print("CSV file is empty.")
        return

    required_columns = {"frequency_hz", "occurrences", "avg_magnitude"}
    if not required_columns.issubset(df.columns):
        print("CSV does not contain the expected columns.")
        print("Found columns:", list(df.columns))
        return

    if "song_name" not in df.columns:
        df["song_name"] = "unknown_song"

    song_name = str(df["song_name"].iloc[0])

    grouped_df = group_nearby_frequencies(df, tolerance_hz=tolerance_hz)
    grouped_df = grouped_df.sort_values("occurrences", ascending=False).head(top_n).copy()

    grouped_df["note_name"] = grouped_df["frequency_hz"].apply(frequency_to_note_name)

    harmonic_candidate_freqs = sorted(grouped_df["frequency_hz"].tolist())
    fundamental, harmonic_matches = find_harmonic_series(harmonic_candidate_freqs)

    print("\nSong:", song_name)
    print("\nTop grouped relax frequencies:")
    print(
        grouped_df[["frequency_hz", "note_name", "occurrences", "avg_magnitude"]]
        .to_string(index=False)
    )

    if fundamental is not None:
        print("\nEstimated fundamental:", round(fundamental, 3), "Hz")
        print("Estimated note:", frequency_to_note_name(fundamental))
        print("Detected harmonic matches:")
        for harmonic_number, expected_freq, matched_freq in harmonic_matches:
            print(
                f"H{harmonic_number}: "
                f"expected={expected_freq:.3f} Hz, "
                f"matched={matched_freq:.3f} Hz "
                f"({frequency_to_note_name(matched_freq)})"
            )
    else:
        print("\nNo harmonic series detected.")

    labels = [
        f"{freq:.1f} Hz\n{note}"
        for freq, note in zip(grouped_df["frequency_hz"], grouped_df["note_name"])
    ]

    plt.figure(figsize=(14, 7))
    bars = plt.bar(labels, grouped_df["occurrences"])

    plt.xticks(rotation=60, ha="right")
    plt.xlabel("Grouped Frequency / Note")
    plt.ylabel("Occurrences")
    plt.title(f"Top Relax Harmonic Peaks - {song_name}")

    for bar, (_, row) in zip(bars, grouped_df.iterrows()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{row['avg_magnitude']:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90
        )

    if harmonic_matches:
        harmonic_text_lines = [
            f"Song: {song_name}",
            f"Estimated f0: {fundamental:.2f} Hz",
            f"Estimated note: {frequency_to_note_name(fundamental)}"
        ]

        for harmonic_number, expected_freq, matched_freq in harmonic_matches:
            harmonic_text_lines.append(
                f"H{harmonic_number}: {matched_freq:.2f} Hz ({frequency_to_note_name(matched_freq)})"
            )

        harmonic_text = "\n".join(harmonic_text_lines)

        plt.gcf().text(
            0.78,
            0.55,
            harmonic_text,
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85)
        )

    plt.tight_layout()

    if save_plot:
        output_path = os.path.splitext(csv_path)[0] + "_plot.png"
        plt.savefig(output_path, dpi=150)
        print("\nPlot saved to:")
        print(output_path)

    if show_plot:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    csv_path = choose_summary_csv()

    if not csv_path:
        print("No CSV selected. Exiting.")
    else:
        plot_relax_harmonics(
            csv_path,
            top_n=15,
            tolerance_hz=15.0,
            save_plot=True,
            show_plot=True
        )