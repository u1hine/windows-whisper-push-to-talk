"""Offline Whisper transcription backed by the local Transformers cache."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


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

    def load(self) -> None:
        """Load the processor and model exclusively from the local cache."""
        wants_cuda = self.requested_device in {"auto", "cuda"}
        self.selected_device = "cuda" if wants_cuda and torch.cuda.is_available() else "cpu"
        if self.requested_device == "cuda" and self.selected_device != "cuda":
            raise RuntimeError("已指定 CUDA，但 PyTorch 未检测到可用 CUDA")

        self.processor = self.processor_factory(self.model_name, local_files_only=True)
        dtype = torch.float16 if self.selected_device == "cuda" else torch.float32
        self.model = self.model_factory(
            self.model_name, local_files_only=True, torch_dtype=dtype
        ).to(self.selected_device)

    def transcribe(self, audio: np.ndarray) -> str:
        """Return a stripped Chinese transcription, or skip imperceptibly short audio."""
        if audio.size < 800:
            return ""
        if self.processor is None or self.model is None:
            raise RuntimeError("转写模型尚未加载")

        batch = self.processor(
            audio, sampling_rate=16_000, return_tensors="pt"
        ).to(self.selected_device)
        with torch.inference_mode():
            token_ids = self.model.generate(**batch, language="zh", task="transcribe")
        return self.processor.batch_decode(token_ids, skip_special_tokens=True)[0].strip()
