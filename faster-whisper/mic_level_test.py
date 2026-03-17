import time
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
DEVICE = 1      # input device index của bạn
CHANNELS = 1

def rms_int16(x: np.ndarray) -> float:
    x = x.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x) + 1e-12))

print("Testing mic level for 10 seconds... Speak and watch RMS. Ctrl+C to stop.")
with sd.InputStream(samplerate=SAMPLE_RATE, device=DEVICE, channels=CHANNELS, dtype="int16") as stream:
    for _ in range(100):  # ~10s (sleep 0.1)
        data, overflowed = stream.read(1600)  # 0.1s
        r = rms_int16(data[:, 0])
        print(f"RMS={r:.5f} overflow={overflowed}")
        time.sleep(0.1)