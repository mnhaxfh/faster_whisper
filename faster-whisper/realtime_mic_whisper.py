import queue
import sys
import time
import tempfile
import wave

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


SAMPLE_RATE = 16000
CHANNELS = 1

BLOCK_SECONDS = 0.5
CHUNK_SECONDS = 2.0
MAX_BUFFER_SECONDS = 10.0

RMS_SPEECH_THRESHOLD = 0.012
MIN_SPEECH_SECONDS = 0.6


def rms(x: np.ndarray) -> float:
    x = x.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def write_wav_int16(path: str, audio_int16: np.ndarray, sample_rate: int):
    audio_int16 = np.asarray(audio_int16, dtype=np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


def make_model():
    # ưu tiên GPU
    try:
        return WhisperModel("small", device="cuda", compute_type="float16")
    except Exception as e:
        print("CUDA init failed, falling back to CPU int8.")
        print("Error:", repr(e))
        return WhisperModel("small", device="cpu", compute_type="int8")


def main():
    INPUT_DEVICE = 1  # mic index bạn đưa

    # model = make_model()
    model = WhisperModel("small", device="cpu", compute_type="int8")

    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    block_frames = int(BLOCK_SECONDS * SAMPLE_RATE)
    chunk_frames = int(CHUNK_SECONDS * SAMPLE_RATE)
    max_buffer_frames = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)

    buffer = np.zeros((0,), dtype=np.int16)

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        audio_q.put(indata[:, 0].copy())

    print("Starting realtime mic transcription (Ctrl+C to stop)...\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=block_frames,
            device=INPUT_DEVICE,
            callback=callback,
        ):
            speech_frames = 0
            collected_frames = 0
            last_printed = ""

            while True:
                block = audio_q.get()
                buffer = np.concatenate([buffer, block])

                if buffer.shape[0] > max_buffer_frames:
                    buffer = buffer[-max_buffer_frames:]

                if rms(block) > RMS_SPEECH_THRESHOLD:
                    speech_frames += block.shape[0]
                collected_frames += block.shape[0]

                if collected_frames >= chunk_frames:
                    speech_seconds = speech_frames / SAMPLE_RATE
                    speech_frames = 0
                    collected_frames = 0

                    if speech_seconds < MIN_SPEECH_SECONDS:
                        continue

                    audio_to_transcribe = buffer[-chunk_frames:].copy()

                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                        wav_path = f.name
                    write_wav_int16(wav_path, audio_to_transcribe, SAMPLE_RATE)

                    segments, info = model.transcribe(
                        wav_path,
                        language="vi",
                        vad_filter=True,
                        beam_size=1,
                    )

                    text = "".join(seg.text for seg in segments).strip()
                    if text and text != last_printed:
                        print(text)
                        last_printed = text

                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()