import numpy as np
import pytest
import torch

from push_to_talk.transcriber import WhisperTranscriber


class Batch(dict):
    def to(self, device):
        self["moved_to"] = device
        return self


class Processor:
    def __call__(self, audio, **kwargs):
        self.audio = audio
        self.call = kwargs
        return Batch(input_features="features")

    def batch_decode(self, ids, skip_special_tokens):
        return [" 你好。 "]


class Model:
    def to(self, device):
        self.device = device
        return self

    def generate(self, **kwargs):
        self.generated = kwargs
        return [[1, 2]]


def test_load_uses_only_cached_files_and_transcribes_in_chinese():
    """Fails if loading can contact Hugging Face or generation loses zh/transcribe."""
    calls, processor, model = [], Processor(), Model()

    def processor_factory(name, **kwargs):
        calls.append(("processor", name, kwargs))
        return processor

    def model_factory(name, **kwargs):
        calls.append(("model", name, kwargs))
        return model

    transcriber = WhisperTranscriber(
        "openai/whisper-base", "cpu", processor_factory, model_factory
    )

    transcriber.load()

    assert all(call[2]["local_files_only"] is True for call in calls)
    assert calls[1][2]["dtype"] is torch.float32
    assert "torch_dtype" not in calls[1][2]
    assert transcriber.transcribe(np.ones(16000, np.float32)) == "你好。"
    assert processor.call == {"sampling_rate": 16000, "return_tensors": "pt"}
    assert model.generated["language"] == "zh"
    assert model.generated["task"] == "transcribe"
    assert model.device == "cpu"


def test_empty_or_too_short_audio_skips_unloaded_model():
    """Fails if silence attempts inference before the model is loaded."""
    transcriber = WhisperTranscriber(
        "model", "cpu", lambda *args, **kwargs: None, lambda *args, **kwargs: None
    )

    assert transcriber.transcribe(np.empty(0, np.float32)) == ""
    assert transcriber.transcribe(np.ones(799, np.float32)) == ""


def test_unloaded_nonempty_audio_explains_that_loading_is_required():
    """Fails if normal audio silently succeeds without loaded model resources."""
    transcriber = WhisperTranscriber(
        "model", "cpu", lambda *args, **kwargs: None, lambda *args, **kwargs: None
    )

    with pytest.raises(RuntimeError, match="模型.*加载"):
        transcriber.transcribe(np.ones(800, np.float32))
