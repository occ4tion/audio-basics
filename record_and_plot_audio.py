from datetime import datetime

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
except ModuleNotFoundError as error:
    raise SystemExit(
        "Missing package. Install the dependencies with: "
        "python -m pip install numpy matplotlib sounddevice soundfile"
    ) from error


SAMPLE_RATE = 8000
DURATION_SECONDS = 2
SAMPLE_COUNT = SAMPLE_RATE * DURATION_SECONDS
SKIP_SAMPLES = 100
INPUT_DEVICE = 14


def record_audio():
    print(f"Recording for {DURATION_SECONDS:g} seconds...")
    audio = sd.rec(
        SAMPLE_COUNT,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=INPUT_DEVICE,
    )
    sd.wait()
    print("Recording complete.")
    return audio, SAMPLE_RATE


def import_audio():
    filename = input("Enter the audio file path: ").strip().strip('"')
    audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
    print(f"Imported {filename} ({sample_rate} Hz).")
    return audio, sample_rate


def plot_audio(audio, sample_rate):
    duration_seconds = len(audio) / sample_rate
    times = np.arange(SKIP_SAMPLES, len(audio)) / sample_rate
    plt.figure()
    plt.plot(times, audio[SKIP_SAMPLES:, 0])
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.title(f"Audio ({sample_rate / 1000:g} kHz)")
    plt.xlim(0, duration_seconds)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.close()


def plot_spectrogram(audio, sample_rate):
    signal = audio[SKIP_SAMPLES:, 0]
    if len(signal) < 2:
        print("Not enough samples to display a spectrogram.")
        return

    nfft = min(256, len(signal))
    plt.figure()
    _, _, _, image = plt.specgram(
        signal,
        NFFT=nfft,
        Fs=sample_rate,
        noverlap=nfft // 2,
    )
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Spectrogram ({sample_rate / 1000:g} kHz)")
    plt.colorbar(image, label="Power/Frequency (dB/Hz)")
    plt.tight_layout()
    plt.show()
    plt.close()


def play_audio(audio, sample_rate):
    print("Playing audio...")
    sd.play(audio, samplerate=sample_rate)
    sd.wait()
    print("Playback complete.")


def save_audio(audio, sample_rate):
    filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f.wav")
    sf.write(filename, audio, sample_rate, subtype="PCM_16")
    print(f"Saved recording to {filename}")


def main():
    recorded_audio = None
    recorded_sample_rate = SAMPLE_RATE

    while True:
        print(
            "\n[R]ecord  [I]mport  [T]ime plot  [G] spectrogram  "
            "[P]layback  [S]ave  [Q]uit"
        )
        choice = input("Choose an option: ").strip().upper()

        if choice == "Q":
            print("Goodbye.")
            break
        if choice == "R":
            recorded_audio, recorded_sample_rate = record_audio()
            continue
        if choice == "I":
            recorded_audio, recorded_sample_rate = import_audio()
            continue
        if choice in ("T", "G", "P", "S") and recorded_audio is None:
            print("No audio loaded yet. Press R to record or I to import a file.")
            continue
        if choice == "T":
            plot_audio(recorded_audio, recorded_sample_rate)
        elif choice == "G":
            plot_spectrogram(recorded_audio, recorded_sample_rate)
        elif choice == "P":
            play_audio(recorded_audio, recorded_sample_rate)
        elif choice == "S":
            save_audio(recorded_audio, recorded_sample_rate)
        else:
            print("Invalid option. Choose R, I, T, G, P, S, or Q.")


if __name__ == "__main__":
    main()
