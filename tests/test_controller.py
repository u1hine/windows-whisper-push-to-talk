import numpy as np
import pytest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread

from push_to_talk.controller import ControllerState, PushToTalkController


class Recorder:
    def __init__(self):
        self.calls = []
        self.is_released = True

    def start(self):
        self.calls.append("start")
        self.is_released = False

    def stop(self):
        self.calls.append("stop")
        self.is_released = True
        return np.ones(1600, dtype=np.float32)

    def close(self):
        self.calls.append("close")
        self.is_released = True


class Transcriber:
    def transcribe(self, audio):
        return "浣犲ソ"


class BlockingTranscriber:
    def __init__(self):
        self.started = Event()
        self.release = Event()

    def transcribe(self, audio):
        self.started.set()
        self.release.wait(timeout=2)
        return "浣犲ソ"


class Injector:
    def __init__(self):
        self.text = []

    def type_text(self, text):
        self.text.append(text)


class View:
    def __init__(self):
        self.states = []

    def show(self, state, detail=None):
        self.states.append((state, detail))


class QueueExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, fn):
        self.jobs.append(fn)

    def run_next(self):
        self.jobs.pop(0)()


class Foreground:
    def __init__(self, token="editor"):
        self.token = token

    def current_token(self):
        return self.token


def build():
    recorder, injector, view = Recorder(), Injector(), View()
    controller = PushToTalkController(recorder, Transcriber(), injector, view, lambda fn: fn())
    return controller, recorder, injector


def test_quick_tap_injects_one_space_without_recording():
    controller, recorder, injector = build()
    assert controller.space_down()
    controller.space_up()
    assert recorder.calls == []
    assert injector.text == [" "]
    assert controller.state is ControllerState.READY


def test_hold_records_transcribes_and_injects_result():
    controller, recorder, injector = build()
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    assert recorder.calls == ["start", "stop"]
    assert injector.text == ["浣犲ソ"]
    assert controller.state is ControllerState.READY


def test_repeated_down_and_busy_input_are_ineligible_without_overlap():
    controller, recorder, injector = build()
    assert controller.space_down()
    assert not controller.space_down()
    controller.hold_elapsed()
    assert not controller.space_down()
    assert recorder.calls == ["start"]


def test_space_up_only_submits_background_stop_and_transcribe():
    recorder, injector, view = Recorder(), Injector(), View()
    executor = QueueExecutor()
    controller = PushToTalkController(recorder, Transcriber(), injector, view, executor.submit)
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    assert recorder.calls == ["start"]
    assert controller.state is ControllerState.TRANSCRIBING
    executor.run_next()
    assert recorder.calls == ["start", "stop"]
    assert injector.text == ["浣犲ソ"]


def test_close_prevents_pending_tap_and_queued_transcription_from_injecting():
    recorder, injector, view = Recorder(), Injector(), View()
    executor = QueueExecutor()
    controller = PushToTalkController(recorder, Transcriber(), injector, view, executor.submit)
    controller.space_down()
    controller.close()
    controller.space_up()
    assert injector.text == []
    assert controller.state is ControllerState.STOPPING

    controller = PushToTalkController(recorder, Transcriber(), injector, view, executor.submit)
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    controller.close()
    executor.run_next()
    assert injector.text == []
    assert controller.state is ControllerState.STOPPING


def test_close_during_running_transcription_prevents_injection():
    recorder, injector, view = Recorder(), Injector(), View()
    transcriber = BlockingTranscriber()
    with ThreadPoolExecutor(max_workers=1) as executor:
        controller = PushToTalkController(recorder, transcriber, injector, view, executor.submit)
        controller.space_down()
        controller.hold_elapsed()
        controller.space_up()
        assert transcriber.started.wait(timeout=2)
        controller.close()
        transcriber.release.set()
    assert injector.text == []
    assert controller.state is ControllerState.STOPPING


def test_submit_failure_recovers_to_ready_and_reports_error():
    recorder, injector, view = Recorder(), Injector(), View()

    def reject(_fn):
        raise RuntimeError("executor closed")

    controller = PushToTalkController(recorder, Transcriber(), injector, view, reject)
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    assert recorder.calls == ["start", "stop"]
    assert controller.state is ControllerState.READY
    assert view.states[-1] == ("错误", "executor closed")


def test_submit_failure_falls_back_to_close_when_stop_cleanup_fails():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_stop():
        recorder.calls.append("stop")
        raise RuntimeError("stop failed")

    def close():
        recorder.calls.append("close")
        recorder.is_released = True

    recorder.stop = fail_stop
    recorder.close = close

    def reject(_fn):
        raise RuntimeError("executor closed")

    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, reject
    )
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert recorder.calls == ["start", "stop", "close"]
    assert controller.state is ControllerState.READY
    assert view.states[-1] == (
        "错误",
        "executor closed；录音清理失败：stop failed",
    )


def test_submit_failure_stops_controller_when_stop_and_close_both_fail():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_stop():
        recorder.calls.append("stop")
        raise RuntimeError("stop failed")

    def fail_close():
        recorder.calls.append("close")
        raise RuntimeError("close failed")

    recorder.stop = fail_stop
    recorder.close = fail_close

    def reject(_fn):
        raise RuntimeError("executor closed")

    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, reject
    )
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert recorder.calls == ["start", "stop", "close"]
    assert controller.state is ControllerState.STOPPING
    assert view.states[-1] == (
        "错误",
        "executor closed；致命清理错误：无法确认录音资源已释放（stop failed; close failed）",
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    assert recorder.calls == ["start", "stop", "close"]
    assert injector.text == []


def test_submit_failure_stops_controller_when_stop_fails_without_close():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_stop():
        recorder.calls.append("stop")
        raise RuntimeError("stop failed")

    recorder.stop = fail_stop
    recorder.close = None

    def reject(_fn):
        raise RuntimeError("executor closed")

    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, reject
    )
    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert recorder.calls == ["start", "stop"]
    assert controller.state is ControllerState.STOPPING
    assert view.states[-1] == (
        "错误",
        "executor closed；致命清理错误：无法确认录音资源已释放（stop failed; recorder 未提供 close()）",
    )


def test_recorder_start_error_returns_to_ready_and_reports_error():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_start():
        raise RuntimeError("麦克风启动失败")

    recorder.start = fail_start
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()

    assert controller.state is ControllerState.READY
    assert view.states[-1] == ("错误", "麦克风启动失败")


def test_recorder_stop_error_returns_to_ready_and_reports_error():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_stop():
        raise RuntimeError("麦克风停止失败")

    recorder.stop = fail_stop
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert controller.state is ControllerState.READY
    assert view.states[-1] == ("错误", "麦克风停止失败")


def test_transcription_error_returns_to_ready_and_reports_error():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_transcription(_audio):
        raise RuntimeError("推理失败")

    transcriber = Transcriber()
    transcriber.transcribe = fail_transcription
    controller = PushToTalkController(
        recorder, transcriber, injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert controller.state is ControllerState.READY
    assert view.states[-1] == ("错误", "推理失败")


def test_injection_error_reports_the_recognized_text_for_manual_recovery():
    recorder, injector, view = Recorder(), Injector(), View()

    def fail_injection(_text):
        raise OSError("SendInput failed")

    injector.type_text = fail_injection
    transcriber = Transcriber()
    transcriber.transcribe = lambda _audio: "测试文本"
    controller = PushToTalkController(
        recorder, transcriber, injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert controller.state is ControllerState.READY
    assert view.states[-1] == (
        "错误",
        "SendInput failed；识别结果：测试文本",
    )


def test_start_error_with_unreleased_stream_keeps_controller_fail_closed():
    """Fails if a start/close failure permits another recording over a leaked stream."""
    recorder, injector, view = Recorder(), Injector(), View()
    recorder.is_released = False
    recorder.start = lambda: (_ for _ in ()).throw(RuntimeError("start failed"))
    recorder.close = lambda: (_ for _ in ()).throw(RuntimeError("close failed"))
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()

    assert controller.state is ControllerState.STOPPING
    assert view.states[-1] == (
        "错误",
        "start failed；致命清理错误：无法确认录音资源已释放（close failed）",
    )


def test_background_stop_error_with_unreleased_stream_keeps_controller_fail_closed():
    """Fails if the normal worker path returns READY after stop and close both fail."""
    recorder, injector, view = Recorder(), Injector(), View()
    recorder.is_released = False
    recorder.stop = lambda: (_ for _ in ()).throw(RuntimeError("stop failed"))
    recorder.close = lambda: (_ for _ in ()).throw(RuntimeError("close failed"))
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert controller.state is ControllerState.STOPPING
    assert view.states[-1] == (
        "错误",
        "stop failed；致命清理错误：无法确认录音资源已释放（close failed）",
    )


def test_concurrent_close_cannot_be_overwritten_by_released_stop_error():
    """A late stop error must not reopen a controller that close made terminal."""

    class RecorderWhoseStopFailsAfterClose(Recorder):
        def __init__(self):
            super().__init__()
            self.stop_started = Event()
            self.allow_stop_error = Event()

        def stop(self):
            self.calls.append("stop")
            self.stop_started.set()
            if not self.allow_stop_error.wait(timeout=2):
                raise RuntimeError("test did not release stop")
            raise RuntimeError("stop failed after concurrent close")

    recorder = RecorderWhoseStopFailsAfterClose()
    injector, view = Injector(), View()
    executor = QueueExecutor()
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, executor.submit
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    worker = Thread(target=executor.run_next)
    worker.start()
    assert recorder.stop_started.wait(timeout=2)

    controller.close()
    recorder.allow_stop_error.set()
    worker.join(timeout=2)
    assert not worker.is_alive()

    accepted = controller.space_down()
    controller.hold_elapsed()

    assert controller.state is ControllerState.STOPPING
    assert accepted is False
    assert recorder.calls == ["start", "stop", "close"]


@pytest.mark.parametrize("failure_point", ["start", "stop"])
def test_grouped_recorder_failure_keeps_each_actionable_error(failure_point):
    """Fails if ExceptionGroup is rendered only as an opaque sub-exception count."""
    recorder, injector, view = Recorder(), Injector(), View()
    recorder.is_released = False
    grouped_error = ExceptionGroup(
        "录音后端失败",
        [RuntimeError(f"{failure_point} failed"), RuntimeError("initial close failed")],
    )
    setattr(
        recorder,
        failure_point,
        lambda: (_ for _ in ()).throw(grouped_error),
    )
    recorder.close = lambda: (_ for _ in ()).throw(RuntimeError("retry close failed"))
    controller = PushToTalkController(
        recorder, Transcriber(), injector, view, lambda function: function()
    )

    controller.space_down()
    controller.hold_elapsed()
    if failure_point == "stop":
        controller.space_up()

    assert controller.state is ControllerState.STOPPING
    detail = view.states[-1][1]
    assert f"{failure_point} failed" in detail
    assert "initial close failed" in detail
    assert "retry close failed" in detail


def test_transcription_injects_when_release_window_is_still_foreground():
    """Fails if the release target is not consulted before successful injection."""
    recorder, injector, view = Recorder(), Injector(), View()
    foreground = Foreground("editor")
    executor = QueueExecutor()
    controller = PushToTalkController(
        recorder,
        Transcriber(),
        injector,
        view,
        executor.submit,
        foreground=foreground,
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    executor.run_next()

    assert injector.text == ["浣犲ソ"]
    assert view.states[-1] == ("准备就绪", "浣犲ソ")


def test_transcription_does_not_inject_after_focus_changes_from_release_window():
    """Fails if recognized speech can be typed into a window focused during inference."""
    recorder, injector, view = Recorder(), Injector(), View()
    foreground = Foreground("editor")
    executor = QueueExecutor()
    controller = PushToTalkController(
        recorder,
        Transcriber(),
        injector,
        view,
        executor.submit,
        foreground=foreground,
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()
    foreground.token = "chat"
    executor.run_next()

    assert injector.text == []
    assert view.states[-1] == (
        "准备就绪",
        "焦点已变化，未自动输入；识别结果：浣犲ソ",
    )


def test_transcription_does_not_inject_without_a_release_window_token():
    """Fails if two missing HWND values are treated as a verified target match."""
    recorder, injector, view = Recorder(), Injector(), View()
    foreground = Foreground(None)
    controller = PushToTalkController(
        recorder,
        Transcriber(),
        injector,
        view,
        lambda function: function(),
        foreground=foreground,
    )

    controller.space_down()
    controller.hold_elapsed()
    controller.space_up()

    assert injector.text == []
    assert view.states[-1] == (
        "准备就绪",
        "焦点已变化，未自动输入；识别结果：浣犲ソ",
    )
