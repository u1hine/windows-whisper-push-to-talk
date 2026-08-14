import numpy as np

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
