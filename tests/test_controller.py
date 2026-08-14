import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from push_to_talk.controller import ControllerState, PushToTalkController


class Recorder:
    def __init__(self):
        self.calls = []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")
        return np.ones(1600, dtype=np.float32)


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


def test_repeated_down_and_busy_input_are_consumed_without_overlap():
    controller, recorder, injector = build()
    assert controller.space_down()
    assert controller.space_down()
    controller.hold_elapsed()
    assert controller.space_down()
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
