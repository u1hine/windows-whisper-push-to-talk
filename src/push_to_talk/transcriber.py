"""Offline Whisper transcription backed by the local Transformers cache."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


MAX_AUDIO_SAMPLES = 30 * 16_000


class WhisperTranscriber:
    """Load a cached Whisper model and transcribe 16 kHz mono audio as Chinese."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        processor_factory: Callable[..., Any] = AutoProcessor.from_pretrained,
        model_factory: Callable[..., Any] = AutoModelForSpeechSeq2Seq.from_pretrained,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.processor_factory = processor_factory
        self.model_factory = model_factory
        self.processor: Any | None = None
        self.model: Any | None = None
        self.selected_device = "cpu"
        self.fallback_reason: str | None = None

    def load(self) -> None:
        """Load the processor and model exclusively from the local cache."""
        wants_cuda = self.requested_device in {"auto", "cuda"}
        cuda_available = wants_cuda and torch.cuda.is_available()
        if self.requested_device == "cuda" and not cuda_available:
            raise RuntimeError("已指定 CUDA，但 PyTorch 未检测到可用 CUDA")

        self.processor = None
        self.model = None
        self.fallback_reason = None
        if not cuda_available:
            self._load_for_device("cpu")
            return

        try:
            self._load_for_device("cuda")
        except Exception as cuda_error:
            self.processor = None
            self.model = None
            if self.requested_device == "cuda":
                raise

            self.fallback_reason = str(cuda_error)
            cuda_error.__traceback__ = None
            gc.collect()
            cleanup_error = self._empty_cuda_cache()
            if cleanup_error is not None:
                self.fallback_reason += f"；CUDA 缓存清理失败：{cleanup_error}"
            try:
                self._load_for_device("cpu")
            except Exception as cpu_error:
                self.processor = None
                self.model = None
                causes: list[Exception] = [cuda_error]
                if cleanup_error is not None:
                    causes.append(cleanup_error)
                causes.append(cpu_error)
                raise RuntimeError("CUDA 加载失败，且 CPU 回退加载失败") from ExceptionGroup(
                    "模型加载失败", causes
                )

    def _load_for_device(self, device: str) -> None:
        processor = self.processor_factory(self.model_name, local_files_only=True)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = self.model_factory(
            self.model_name, local_files_only=True, dtype=dtype
        )
        model = model.to(device)
        self.processor = processor
        self.model = model
        self.selected_device = device

    @staticmethod
    def _empty_cuda_cache() -> Exception | None:
        try:
            torch.cuda.empty_cache()
        except Exception as exc:
            return exc
        return None

    def transcribe(self, audio: np.ndarray) -> str:
        """Return a stripped Chinese transcription, or skip imperceptibly short audio."""
        if audio.size < 800:
            return ""
        if audio.size > MAX_AUDIO_SAMPLES:
            raise ValueError("音频超过 30 秒上限，无法在单次 Whisper 转写中完整处理")
        if self.processor is None or self.model is None:
            raise RuntimeError("转写模型尚未加载")

        batch = self.processor(
            audio, sampling_rate=16_000, return_tensors="pt"
        ).to(self.selected_device)
        with torch.inference_mode():
            token_ids = self.model.generate(**batch, language="zh", task="transcribe")
        return self.processor.batch_decode(token_ids, skip_special_tokens=True)[0].strip()
