import numpy as np
import pytest
import torch
import weakref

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


def test_audio_longer_than_thirty_seconds_is_rejected_before_inference():
    """Fails if direct callers can still trigger Whisper's silent truncation."""
    transcriber = WhisperTranscriber(
        "model", "cpu", lambda *args, **kwargs: Processor(), lambda *args, **kwargs: Model()
    )
    transcriber.load()

    with pytest.raises(ValueError, match="30 秒"):
        transcriber.transcribe(np.ones(30 * 16_000 + 1, np.float32))


def test_auto_reloads_fresh_model_on_cpu_after_cuda_migration_failure(monkeypatch):
    """Fails if auto mode trusts CUDA availability without recovering load failures."""
    processors = []
    models = []
    empty_cache_calls = []

    class MigratingModel(Model):
        def __init__(self, fail_device=None):
            self.fail_device = fail_device

        def to(self, device):
            if device == self.fail_device:
                raise RuntimeError("CUDA driver mismatch")
            return super().to(device)

    def processor_factory(_name, **_kwargs):
        processor = Processor()
        processors.append(processor)
        return processor

    def model_factory(_name, **kwargs):
        model = MigratingModel("cuda" if kwargs["dtype"] is torch.float16 else None)
        models.append((model, kwargs["dtype"]))
        return model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True))
    transcriber = WhisperTranscriber(
        "openai/whisper-base", "auto", processor_factory, model_factory
    )

    transcriber.load()

    assert len(processors) == 2
    assert [dtype for _model, dtype in models] == [torch.float16, torch.float32]
    assert transcriber.processor is processors[1]
    assert transcriber.model is models[1][0]
    assert transcriber.selected_device == "cpu"
    assert "CUDA driver mismatch" in transcriber.fallback_reason
    assert empty_cache_calls == [True]


def test_explicit_cuda_load_failure_is_not_retried_on_cpu(monkeypatch):
    """Fails if an explicit CUDA request silently changes the requested device."""
    model_dtypes = []

    class FailingModel(Model):
        def to(self, _device):
            raise RuntimeError("CUDA allocation failed")

    def model_factory(_name, **kwargs):
        model_dtypes.append(kwargs["dtype"])
        return FailingModel()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    transcriber = WhisperTranscriber(
        "openai/whisper-base", "cuda", lambda *_args, **_kwargs: Processor(), model_factory
    )

    with pytest.raises(RuntimeError, match="CUDA allocation failed"):
        transcriber.load()

    assert model_dtypes == [torch.float16]
    assert transcriber.processor is None
    assert transcriber.model is None


def test_auto_releases_failed_cuda_model_before_emptying_cache(monkeypatch):
    """Fails if the caught migration traceback retains the partial CUDA model."""
    cuda_model_ref = None
    released_at_empty_cache = []

    class FailingCudaModel(Model):
        def to(self, _device):
            raise RuntimeError("migration failed")

    def model_factory(_name, **kwargs):
        nonlocal cuda_model_ref
        if kwargs["dtype"] is torch.float16:
            model = FailingCudaModel()
            cuda_model_ref = weakref.ref(model)
            return model
        return Model()

    def empty_cache():
        assert cuda_model_ref is not None
        released_at_empty_cache.append(cuda_model_ref() is None)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    transcriber = WhisperTranscriber(
        "openai/whisper-base",
        "auto",
        lambda *_args, **_kwargs: Processor(),
        model_factory,
    )

    transcriber.load()

    assert released_at_empty_cache == [True]
    assert transcriber.selected_device == "cpu"
