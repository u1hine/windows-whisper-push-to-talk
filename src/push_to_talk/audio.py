"""Capture mono, 16 kHz microphone audio for transcription."""

from __future__ import annotations

from threading import Lock
from typing import Callable

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16_000
MAX_RECORDING_SECONDS = 30
MAX_RECORDING_SAMPLES = SAMPLE_RATE * MAX_RECORDING_SECONDS


class RecordingTooLongError(RuntimeError):
    """Raised after safely releasing a recording that exceeded the model window."""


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
        self._sample_count = 0
        self._limit_reached = False
        self._lock = Lock()
        self._lifecycle_lock = Lock()

    @property
    def is_released(self) -> bool:
        with self._lifecycle_lock:
            return self._stream is None

    def start(self) -> None:
        """Start a fresh recording."""
        with self._lifecycle_lock:
            if self._stream is not None:
                raise RuntimeError("recorder is already running")
            with self._lock:
                self._blocks = []
                self._sample_count = 0
                self._limit_reached = False
            stream = self.stream_factory(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=self.input_device,
                callback=self._callback,
            )
            self._stream = stream
            try:
                stream.start()
            except BaseException as start_error:
                try:
                    stream.close()
                except BaseException as close_error:
                    raise BaseExceptionGroup(
                        "录音启动失败且流关闭失败", [start_error, close_error]
                    )
                self._stream = None
                raise

    def _callback(self, indata, frames, time_info, status) -> None:
        """Copy callback-owned memory before SoundDevice reuses it."""
        samples = indata[:, 0]
        with self._lock:
            remaining = MAX_RECORDING_SAMPLES - self._sample_count
            if samples.size > remaining:
                self._limit_reached = True
            if remaining <= 0:
                return
            copied = samples[:remaining].copy()
            self._blocks.append(copied)
            self._sample_count += copied.size

    def stop(self) -> np.ndarray:
        """Stop and release the stream, returning all captured samples."""
        with self._lifecycle_lock:
            stream = self._stream
            if stream is not None:
                stop_error: BaseException | None = None
                close_error: BaseException | None = None
                try:
                    stream.stop()
                except BaseException as exc:
                    stop_error = exc
                try:
                    stream.close()
                except BaseException as exc:
                    close_error = exc
                else:
                    self._stream = None
                errors = [
                    error for error in (stop_error, close_error) if error is not None
                ]
                if len(errors) > 1:
                    raise BaseExceptionGroup("录音停止和流关闭失败", errors)
                if errors:
                    raise errors[0]
            with self._lock:
                if self._limit_reached:
                    raise RecordingTooLongError(
                        f"录音超过 {MAX_RECORDING_SECONDS} 秒上限，请缩短后重试"
                    )
                if not self._blocks:
                    return np.empty(0, dtype=np.float32)
                return np.concatenate(self._blocks).astype(np.float32, copy=False)

    def close(self) -> None:
        """Release an active stream, if any."""
        with self._lifecycle_lock:
            stream = self._stream
            if stream is None:
                return
            stream.close()
            self._stream = None


def list_input_devices() -> list[str]:
    """Return human-readable names of devices that accept microphone input."""
    return [
        f"{i}: {device['name']}"
        for i, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]
