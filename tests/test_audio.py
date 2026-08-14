import numpy as np
import pytest
from threading import Thread

from push_to_talk.audio import AudioRecorder


MAX_RECORDING_SAMPLES = 30 * 16_000


class Stream:
    def __init__(self, callback, **kwargs):
        self.callback, self.calls = callback, []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")


class FailingStream(Stream):
    def start(self):
        self.calls.append("start")
        raise RuntimeError("device unavailable")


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


def test_start_rejects_duplicate_start_without_replacing_stream():
    streams = []

    def factory(**kwargs):
        stream = Stream(**kwargs)
        streams.append(stream)
        return stream

    recorder = AudioRecorder(stream_factory=factory)
    recorder.start()

    try:
        recorder.start()
    except RuntimeError as error:
        assert str(error) == "recorder is already running"
    else:
        raise AssertionError("duplicate start must be rejected")

    assert len(streams) == 1
    assert streams[0].calls == ["start"]
    recorder.stop()


def test_start_failure_closes_stream_and_allows_retry():
    streams = []

    def factory(**kwargs):
        stream = FailingStream(**kwargs) if not streams else Stream(**kwargs)
        streams.append(stream)
        return stream

    recorder = AudioRecorder(stream_factory=factory)
    try:
        recorder.start()
    except RuntimeError as error:
        assert str(error) == "device unavailable"
    else:
        raise AssertionError("failing stream must propagate its start error")

    assert streams[0].calls == ["start", "close"]
    recorder.start()
    assert streams[1].calls == ["start"]
    recorder.stop()


def test_stop_includes_callback_block_completed_concurrently():
    class CallbackDuringStopStream(Stream):
        def stop(self):
            self.calls.append("stop")
            worker = Thread(
                target=self.callback,
                args=(np.array([[0.4]], dtype=np.float32), 1, None, None),
            )
            worker.start()
            worker.join()

    recorder = AudioRecorder(stream_factory=lambda **kwargs: CallbackDuringStopStream(**kwargs))
    recorder.start()
    np.testing.assert_allclose(recorder.stop(), [0.4])


def test_start_failure_retains_stream_until_a_later_close_succeeds():
    """Fails if a failed cleanup loses the only handle that can release the device."""
    class StartAndCloseFailingStream(Stream):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_attempts = 0

        def start(self):
            self.calls.append("start")
            raise RuntimeError("start failed")

        def close(self):
            self.calls.append("close")
            self.close_attempts += 1
            if self.close_attempts < 3:
                raise RuntimeError(f"close failed {self.close_attempts}")

    stream_holder = {}

    def factory(**kwargs):
        stream_holder["stream"] = StartAndCloseFailingStream(**kwargs)
        return stream_holder["stream"]

    recorder = AudioRecorder(stream_factory=factory)

    with pytest.raises(ExceptionGroup) as start_error:
        recorder.start()
    assert [str(error) for error in start_error.value.exceptions] == [
        "start failed",
        "close failed 1",
    ]
    assert not recorder.is_released

    with pytest.raises(RuntimeError, match="close failed 2"):
        recorder.close()
    assert not recorder.is_released

    recorder.close()
    assert recorder.is_released
    assert stream_holder["stream"].calls == ["start", "close", "close", "close"]


def test_stop_failure_retains_stream_until_a_later_close_succeeds():
    """Fails if stop clears ownership before close has confirmed release."""
    class StopAndCloseFailingStream(Stream):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_attempts = 0

        def stop(self):
            self.calls.append("stop")
            raise RuntimeError("stop failed")

        def close(self):
            self.calls.append("close")
            self.close_attempts += 1
            if self.close_attempts < 3:
                raise RuntimeError(f"close failed {self.close_attempts}")

    stream_holder = {}

    def factory(**kwargs):
        stream_holder["stream"] = StopAndCloseFailingStream(**kwargs)
        return stream_holder["stream"]

    recorder = AudioRecorder(stream_factory=factory)
    recorder.start()

    with pytest.raises(ExceptionGroup) as stop_error:
        recorder.stop()
    assert [str(error) for error in stop_error.value.exceptions] == [
        "stop failed",
        "close failed 1",
    ]
    assert not recorder.is_released

    with pytest.raises(RuntimeError, match="close failed 2"):
        recorder.close()
    assert not recorder.is_released

    recorder.close()
    assert recorder.is_released
    assert stream_holder["stream"].calls == [
        "start",
        "stop",
        "close",
        "close",
        "close",
    ]


def test_recording_over_thirty_seconds_is_bounded_and_reported():
    """Fails if Whisper would silently truncate while recorder memory keeps growing."""
    holder = {}

    def factory(**kwargs):
        holder["stream"] = Stream(**kwargs)
        return holder["stream"]

    recorder = AudioRecorder(stream_factory=factory)
    recorder.start()
    holder["stream"].callback(
        np.ones((MAX_RECORDING_SAMPLES, 1), dtype=np.float32),
        MAX_RECORDING_SAMPLES,
        None,
        None,
    )
    holder["stream"].callback(
        np.ones((1, 1), dtype=np.float32), 1, None, None
    )

    with pytest.raises(RuntimeError, match="30 秒"):
        recorder.stop()

    assert sum(block.size for block in recorder._blocks) == MAX_RECORDING_SAMPLES
    assert recorder.is_released
