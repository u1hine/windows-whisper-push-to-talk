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
    assert controller.state is ControllerState.READY
    assert view.states[-1] == ("错误", "executor closed")
