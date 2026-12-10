from src.live_visualizer import LiveSpectrumVisualizer


def main():
    visualizer = LiveSpectrumVisualizer(
        audio=None,
        sample_rate=None,
        window_size=2048,
        update_interval=0.08
    )
    visualizer.start()


if __name__ == "__main__":
    main()