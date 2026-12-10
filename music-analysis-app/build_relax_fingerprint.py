import os
import math
import glob
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = "results"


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
    weighted_mag_sum = sum(row["avg_magnitude"] * row["occurrences"] for row in group_rows)

    grouped_freq = weighted_freq_sum / total_occurrences
    grouped_avg_mag = weighted_mag_sum / total_occurrences

    songs = sorted(set(str(row["song_name"]) for row in group_rows if "song_name" in row))
    song_count = len(songs)

    return {
        "frequency_hz": grouped_freq,
        "occurrences": total_occurrences,
        "avg_magnitude": grouped_avg_mag,
        "song_count": song_count,
        "songs": ", ".join(songs)
    }


def find_harmonic_series(frequencies, tolerance_ratio=0.05, max_harmonic=10):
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


def load_all_summary_csvs(results_dir):
    pattern = os.path.join(results_dir, "*_summary.csv")
    files = glob.glob(pattern)

    if not files:
        return pd.DataFrame(), []

    dataframes = []
    for file_path in files:
        try:
            df = pd.read_csv(file_path)
            df["source_file"] = os.path.basename(file_path)

            if "song_name" not in df.columns:
                df["song_name"] = "unknown_song"

            dataframes.append(df)
        except Exception as e:
            print(f"Skipping {file_path} due to error: {e}")

    if not dataframes:
        return pd.DataFrame(), files

    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df, files


def build_relax_fingerprint(results_dir="results", top_n=20, tolerance_hz=15.0):
    combined_df, files = load_all_summary_csvs(results_dir)

    if combined_df.empty:
        print("No summary CSV files found in:", results_dir)
        return

    required_columns = {"frequency_hz", "occurrences", "avg_magnitude", "song_name"}
    if not required_columns.issubset(combined_df.columns):
        print("Combined data is missing required columns.")
        print("Found columns:", list(combined_df.columns))
        return

    print("\nSummary files used:")
    for f in files:
        print("-", os.path.basename(f))

    grouped_df = group_nearby_frequencies(combined_df, tolerance_hz=tolerance_hz)

    # Sort by total occurrences only
    grouped_df = grouped_df.sort_values(
        "occurrences",
        ascending=False
    ).reset_index(drop=True)

    grouped_df["note_name"] = grouped_df["frequency_hz"].apply(frequency_to_note_name)

    fingerprint_df = grouped_df.head(top_n).copy()

    harmonic_candidate_freqs = sorted(fingerprint_df["frequency_hz"].tolist())
    fundamental, harmonic_matches = find_harmonic_series(harmonic_candidate_freqs)

    print("\nRelax Harmonic Fingerprint:")
    print(
        fingerprint_df[
            ["frequency_hz", "note_name", "song_count", "occurrences", "avg_magnitude"]
        ].to_string(index=False)
    )

    if fundamental is not None:
        print("\nEstimated fingerprint fundamental:", round(fundamental, 3), "Hz")
        print("Estimated note:", frequency_to_note_name(fundamental))
        print("Detected harmonic matches:")
        for harmonic_number, expected_freq, matched_freq in harmonic_matches:
            print(
                f"H{harmonic_number}: "
                f"expected={expected_freq:.3f} Hz, "
                f"matched={matched_freq:.3f} Hz "
                f"({frequency_to_note_name(matched_freq)})"
            )

    labels = [
        f"{freq:.1f} Hz\n{note}"
        for freq, note in zip(fingerprint_df["frequency_hz"], fingerprint_df["note_name"])
    ]

    plt.figure(figsize=(15, 8))
    bars = plt.bar(labels, fingerprint_df["occurrences"])

    plt.xticks(rotation=60, ha="right")
    plt.xlabel("Grouped Frequency / Note")
    plt.ylabel("Relax Frequency Occurrences")
    plt.title("Personal Relax Harmonic Fingerprint")

    for bar, (_, row) in zip(bars, fingerprint_df.iterrows()):
        text = (
            f"sessions={int(row['song_count'])}\n"
            f"occ={int(row['occurrences'])}\n"
            f"mag={row['avg_magnitude']:.1f}"
        )
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            text,
            ha="center",
            va="bottom",
            fontsize=8
        )

    if harmonic_matches:
        harmonic_text_lines = [
            f"Estimated f0: {fundamental:.2f} Hz",
            f"Estimated note: {frequency_to_note_name(fundamental)}"
        ]
        for harmonic_number, expected_freq, matched_freq in harmonic_matches:
            harmonic_text_lines.append(
                f"H{harmonic_number}: {matched_freq:.2f} Hz ({frequency_to_note_name(matched_freq)})"
            )

        harmonic_text = "\n".join(harmonic_text_lines)

        plt.gcf().text(
            0.80,
            0.55,
            harmonic_text,
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85)
        )

    plt.tight_layout()

    output_csv = os.path.join(results_dir, "relax_fingerprint_summary.csv")
    output_plot = os.path.join(results_dir, "relax_fingerprint_plot.png")

    fingerprint_df.to_csv(output_csv, index=False)
    plt.savefig(output_plot, dpi=150)

    print("\nFingerprint summary saved to:")
    print(output_csv)

    print("\nFingerprint plot saved to:")
    print(output_plot)

    plt.show()


if __name__ == "__main__":
    build_relax_fingerprint(
        results_dir=RESULTS_DIR,
        top_n=20,
        tolerance_hz=15.0
    )