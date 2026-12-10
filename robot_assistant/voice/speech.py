"""Speech to text on the laptop (no audio leaves the machine): push-to-talk recording + Whisper.

Optional dependencies (not needed by the rest of the project): pip install -e ".[voice]"
The Whisper model (default "base.en", ~150 MB) downloads on first use.
"""

from __future__ import annotations

import time

import numpy as np

SAMPLE_RATE = 16_000  # what Whisper expects


class Transcriber:
    def __init__(self, model: str = "base.en"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray | str) -> tuple[str, float]:
        """(text, seconds it took). audio: 16 kHz mono float32 samples, or a path to an audio file."""
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                            condition_on_previous_text=False)
        text = " ".join(s.text for s in segments).strip()
        return text, time.perf_counter() - t0


CHUNK = 0.05  # s per block read from the microphone


class Endpointer:
    """Decides when an utterance is over: speech started, then `silence` seconds below the threshold.
    Pure logic on blocks of samples, so it is tested without a microphone."""

    def __init__(self, threshold: float = 0.02, silence: float = 0.4, max_seconds: float = 4.0,
                 give_up: float = 2.5):
        self.threshold, self.silence, self.max_seconds, self.give_up = threshold, silence, max_seconds, give_up
        self.heard = self.quiet = self.elapsed = 0.0

    def push(self, block: np.ndarray) -> bool:
        """Add a block; True when recording should stop."""
        dt = len(block) / SAMPLE_RATE
        self.elapsed += dt
        loud = float(np.sqrt(np.mean(np.square(block)))) > self.threshold
        if loud:
            self.heard += dt
            self.quiet = 0.0
        elif self.heard > 0:
            self.quiet += dt
        if self.heard > 0 and self.quiet >= self.silence:
            return True  # said something, then stopped talking
        if self.heard == 0 and self.elapsed >= self.give_up:
            return True  # nobody said anything
        return self.elapsed >= self.max_seconds


def record_utterance(endpointer: Endpointer | None = None) -> np.ndarray:
    """Record from the default microphone until the speaker stops (macOS asks for mic permission once)."""
    import sounddevice as sd

    ep = endpointer or Endpointer()
    blocks = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=int(CHUNK * SAMPLE_RATE)) as s:
        while True:
            block, _ = s.read(int(CHUNK * SAMPLE_RATE))
            blocks.append(block[:, 0].copy())
            if ep.push(blocks[-1]):
                break
    return np.concatenate(blocks)
