import numpy as np

from push_to_talk.audio import AudioRecorder


class Stream:
    def __init__(self, callback, **kwargs):
        self.callback, self.calls = callback, []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")


def test_recorder_joins_mono_float32_blocks():
    holder = {}

    def factory(**kwargs):
        holder["stream"] = Stream(**kwargs)
        return holder["stream"]

    recorder = AudioRecorder(stream_factory=factory)
    recorder.start()
    stream = holder["stream"]
    stream.callback(np.array([[0.1], [0.2]], dtype=np.float32), 2, None, None)
    stream.callback(np.array([[0.3]], dtype=np.float32), 1, None, None)
    result = recorder.stop()
    np.testing.assert_allclose(result, [0.1, 0.2, 0.3])
    assert stream.calls == ["start", "stop", "close"]


def test_stop_without_samples_returns_empty_float32_array():
    recorder = AudioRecorder(stream_factory=lambda **kwargs: Stream(**kwargs))
    recorder.start()
    result = recorder.stop()
    assert result.dtype == np.float32 and result.size == 0
