"""Capture mono, 16 kHz microphone audio for transcription."""

from __future__ import annotations

from threading import Lock
from typing import Callable

import numpy as np
import sounddevice as sd


class AudioRecorder:
    """Thread-safe lifecycle wrapper around a SoundDevice input stream."""

    def __init__(
        self,
        input_device: int | None = None,
        stream_factory: Callable = sd.InputStream,
    ) -> None:
        self.input_device = input_device
        self.stream_factory = stream_factory
        self._stream = None
        self._blocks: list[np.ndarray] = []
        self._lock = Lock()
        self._lifecycle_lock = Lock()

    def start(self) -> None:
        """Start a fresh recording."""
        with self._lifecycle_lock:
            if self._stream is not None:
                raise RuntimeError("recorder is already running")
            with self._lock:
                self._blocks = []
            stream = self.stream_factory(
                samplerate=16000,
                channels=1,
                dtype="float32",
                device=self.input_device,
                callback=self._callback,
            )
            self._stream = stream
            try:
                stream.start()
            except BaseException:
                self._stream = None
                stream.close()
                raise

    def _callback(self, indata, frames, time_info, status) -> None:
        """Copy callback-owned memory before SoundDevice reuses it."""
        with self._lock:
            self._blocks.append(indata[:, 0].copy())

    def stop(self) -> np.ndarray:
        """Stop and release the stream, returning all captured samples."""
        with self._lifecycle_lock:
            stream, self._stream = self._stream, None
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()
            with self._lock:
                if not self._blocks:
                    return np.empty(0, dtype=np.float32)
                return np.concatenate(self._blocks).astype(np.float32, copy=False)

    def close(self) -> None:
        """Release an active stream, if any."""
        self.stop()


def list_input_devices() -> list[str]:
    """Return human-readable names of devices that accept microphone input."""
    return [
        f"{i}: {device['name']}"
        for i, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]
