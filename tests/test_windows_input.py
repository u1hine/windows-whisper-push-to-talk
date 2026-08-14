import ctypes
import time
from threading import Event, Lock, Thread, get_ident, get_native_id

import pytest

from push_to_talk import windows_input
from push_to_talk.controller import ControllerState, PushToTalkController
from push_to_talk.windows_input import (
    INJECTED_MARKER,
    HoldGate,
    WindowsKeyboardHook,
    WindowsTextInjector,
    build_unicode_events,
)


def test_unicode_events_have_down_up_pairs_and_internal_marker():
    events = build_unicode_events("你 A")

    assert [event.scan for event in events[::2]] == [0x4F60, 0x20, 0x41]
    assert [event.key_up for event in events] == [False, True] * 3
    assert all(event.extra_info == INJECTED_MARKER for event in events)


def test_unicode_events_encode_non_bmp_characters_as_surrogate_pairs():
    events = build_unicode_events("😀")

    assert [event.scan for event in events[::2]] == [0xD83D, 0xDE00]


def test_ctypes_input_structures_match_windows_pointer_width():
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(windows_input._KEYBDINPUT) == 24
        assert ctypes.sizeof(windows_input._INPUT) == 40
        assert ctypes.sizeof(windows_input._KBDLLHOOKSTRUCT) == 24
        assert windows_input._KBDLLHOOKSTRUCT.dwExtraInfo.offset == 16
    else:
        assert ctypes.sizeof(windows_input._KEYBDINPUT) == 16
        assert ctypes.sizeof(windows_input._INPUT) == 28
        assert ctypes.sizeof(windows_input._KBDLLHOOKSTRUCT) == 20
        assert windows_input._KBDLLHOOKSTRUCT.dwExtraInfo.offset == 16


def test_hold_gate_fires_only_once_while_key_remains_down():
    callbacks = []
    gate = HoldGate(10_000, lambda: callbacks.append("hold"))

    gate.key_down()
    gate.fire_for_test()
    gate.fire_for_test()
    assert callbacks == ["hold"]

    gate.key_up()
    gate.fire_for_test()
    assert callbacks == ["hold"]


def test_hold_gate_ignores_a_cancelled_timer_after_a_new_press(monkeypatch):
    timers = []

    class ManualTimer:
        def __init__(self, _seconds, callback, args=()):
            self.callback = callback
            self.args = args
            self.daemon = False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

        def fire(self):
            self.callback(*self.args)

    monkeypatch.setattr(windows_input, "Timer", ManualTimer)
    callbacks = []
    gate = HoldGate(300, lambda: callbacks.append("hold"))

    gate.key_down()
    stale_timer = timers[-1]
    gate.key_up()
    gate.key_down()
    current_timer = timers[-1]

    stale_timer.fire()
    assert callbacks == []
    current_timer.fire()
    assert callbacks == ["hold"]


def test_key_up_does_not_wait_for_an_in_flight_hold_callback():
    callback_started = Event()
    release_callback = Event()
    key_up_finished = Event()

    def on_hold():
        callback_started.set()
        assert release_callback.wait(timeout=1)

    gate = HoldGate(10_000, on_hold)
    gate.key_down()
    hold_thread = Thread(target=gate.fire_for_test)
    hold_thread.start()
    assert callback_started.wait(timeout=1)

    def release_key():
        gate.key_up()
        key_up_finished.set()

    key_up_thread = Thread(target=release_key)
    key_up_thread.start()
    try:
        assert key_up_finished.wait(timeout=0.05)
    finally:
        release_callback.set()
        hold_thread.join(timeout=1)
        key_up_thread.join(timeout=1)
    assert not hold_thread.is_alive()
    assert not key_up_thread.is_alive()


def test_idle_transition_cannot_lose_a_concurrent_deferred_callback():
    gap_open = Event()
    close_gap = Event()

    class PausingCondition:
        def __init__(self, condition):
            self.condition = condition
            self.armed = False
            self.target_thread = None

        def __enter__(self):
            return self.condition.__enter__()

        def __exit__(self, *args):
            result = self.condition.__exit__(*args)
            if self.armed and get_ident() == self.target_thread:
                self.armed = False
                gap_open.set()
                assert close_gap.wait(timeout=1)
            return result

        def wait(self):
            return self.condition.wait()

        def notify_all(self):
            self.condition.notify_all()

    callback_calls = []
    gate = HoldGate(10_000, lambda: setattr(condition, "armed", True))
    condition = PausingCondition(gate._condition)
    gate._condition = condition
    gate.key_down()

    def fire_hold():
        condition.target_thread = get_ident()
        gate.fire_for_test()

    hold_thread = Thread(target=fire_hold)
    hold_thread.start()
    assert gap_open.wait(timeout=1)

    gate.key_up()
    deferred = gate.defer_until_idle(lambda: callback_calls.append("up"))
    if not deferred:
        callback_calls.append("up")
    close_gap.set()
    hold_thread.join(timeout=1)

    assert not hold_thread.is_alive()
    assert callback_calls == ["up"]
    gate.wait_for_idle()


def test_deferred_release_waits_for_all_in_flight_holds():
    hold_lock = Lock()
    hold_count = 0
    hold_started = [Event(), Event()]
    release_hold = [Event(), Event()]

    def on_hold():
        nonlocal hold_count
        with hold_lock:
            index = hold_count
            hold_count += 1
        hold_started[index].set()
        assert release_hold[index].wait(timeout=1)

    gate = HoldGate(10_000, on_hold)
    gate.key_down()
    first_generation = gate._generation
    first_thread = Thread(target=gate._fire, args=(first_generation,))
    first_thread.start()
    assert hold_started[0].wait(timeout=1)

    gate.key_up()
    gate.key_down()
    second_generation = gate._generation
    second_thread = Thread(target=gate._fire, args=(second_generation,))
    second_thread.start()
    assert hold_started[1].wait(timeout=1)
    gate.key_up()

    releases = []
    assert gate.defer_until_idle(lambda: releases.append("up"))
    release_hold[0].set()
    first_thread.join(timeout=1)
    assert not first_thread.is_alive()
    try:
        assert releases == []
    finally:
        release_hold[1].set()
        second_thread.join(timeout=1)
    assert not second_thread.is_alive()
    assert releases == ["up"]


def test_uninstall_waits_for_in_flight_hold_before_removing_hook():
    hold_started = Event()
    release_hold = Event()
    hold_finished = Event()

    class BlockingHoldController(Controller):
        def hold_elapsed(self):
            hold_started.set()
            try:
                assert release_hold.wait(timeout=1)
            finally:
                hold_finished.set()

    user32 = FakeUser32()
    hook = WindowsKeyboardHook(
        BlockingHoldController(), hold_ms=10_000, user32=user32
    )
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1

    hold_thread = Thread(target=hook.hold_gate.fire_for_test)
    hold_thread.start()
    assert hold_started.wait(timeout=1)

    def release_in_flight_hold():
        release_hold.set()

    release_thread = Thread(target=release_in_flight_hold)
    release_thread.start()
    hook.uninstall()
    hold_thread.join(timeout=1)
    release_thread.join(timeout=1)
    assert not hold_thread.is_alive()
    assert not release_thread.is_alive()
    assert hold_finished.is_set()
    assert len(user32.UnhookWindowsHookEx.calls) == 1


def test_uninstall_must_run_on_installing_thread():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)
    hook.install()
    errors = []

    def uninstall_on_another_thread():
        try:
            hook.uninstall()
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=uninstall_on_another_thread)
    thread.start()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "installing thread" in str(errors[0])
    assert user32.UnhookWindowsHookEx.calls == []
    hook.uninstall()


def test_uninstall_balances_an_accepted_pending_press():
    class Recorder:
        def start(self):
            pass

    class Injector:
        def __init__(self):
            self.text = []

        def type_text(self, text):
            self.text.append(text)

    class Transcriber:
        def transcribe(self, _audio):
            return ""

    class View:
        def show(self, _state, _detail=None):
            pass

    injector = Injector()
    controller = PushToTalkController(
        Recorder(), Transcriber(), injector, View(), lambda function: function()
    )
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1

    hook.uninstall()

    assert controller.state is ControllerState.READY
    assert injector.text == [" "]


def test_uninstall_balances_an_accepted_recording_press():
    class Recorder:
        def __init__(self):
            self.calls = []
            self.started = Event()

        def start(self):
            self.calls.append("start")
            self.started.set()

        def stop(self):
            self.calls.append("stop")
            return []

    class Injector:
        def type_text(self, _text):
            pass

    class Transcriber:
        def transcribe(self, _audio):
            return ""

    class View:
        def show(self, _state, _detail=None):
            pass

    recorder = Recorder()
    controller = PushToTalkController(
        recorder, Transcriber(), Injector(), View(), lambda function: function()
    )
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    hook._dispatcher.enqueue(
        time.monotonic(),
        lambda: hook._dispatcher.submit(hook.hold_gate.fire_for_test),
    )
    assert recorder.started.wait(timeout=1)

    hook.uninstall()

    assert recorder.calls == ["start", "stop"]
    assert controller.state is ControllerState.READY


class FakeFunction:
    def __init__(self, implementation=None):
        self.implementation = implementation
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        if self.implementation is None:
            return 1
        return self.implementation(*args)


class FakeUser32:
    def __init__(self):
        self.SendInput = FakeFunction(lambda count, _inputs, _size: count)
        self.SetWindowsHookExW = FakeFunction(lambda *_args: 0x1234)
        self.CallNextHookEx = FakeFunction(lambda *_args: 77)
        self.UnhookWindowsHookEx = FakeFunction(lambda _hook: 1)
        self.GetMessageW = FakeFunction(lambda *_args: 0)
        self.PeekMessageW = FakeFunction(lambda *_args: 0)
        self.PostThreadMessageW = FakeFunction(lambda *_args: 1)
        self.GetForegroundWindow = FakeFunction(lambda: 0x1234)
        self.TranslateMessage = FakeFunction()
        self.DispatchMessageW = FakeFunction()


class Controller:
    def __init__(self):
        self.calls = []

    def space_down(self):
        self.calls.append("down")
        return True

    def hold_elapsed(self):
        self.calls.append("hold")

    def capture_target(self):
        return "editor"

    def space_up(self, _release_target=None):
        self.calls.append("up")
        return True


def keyboard_event(vk_code, *, flags=0, extra_info=0):
    return windows_input._KBDLLHOOKSTRUCT(
        vkCode=vk_code,
        scanCode=0,
        flags=flags,
        time=0,
        dwExtraInfo=extra_info,
    )


def call_hook(callback, message, event, code=0):
    return callback(code, message, ctypes.addressof(event))


def test_hook_callback_only_performs_bounded_admission_on_callback_thread():
    class ThreadRecordingController(Controller):
        def __init__(self):
            super().__init__()
            self.thread_ids = []
            self.down_called = Event()
            self.up_called = Event()

        def space_down(self):
            self.thread_ids.append(get_ident())
            self.calls.append("down")
            self.down_called.set()
            return True

        def space_up(self, _release_target=None):
            self.thread_ids.append(get_ident())
            self.calls.append("up")
            self.up_called.set()
            return True

    user32 = FakeUser32()
    controller = ThreadRecordingController()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    callback_thread = get_ident()

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert controller.down_called.wait(timeout=1)
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    assert controller.up_called.wait(timeout=1)

    assert controller.calls == ["down", "up"]
    assert controller.thread_ids[0] == callback_thread
    assert controller.thread_ids[1] != callback_thread
    hook.uninstall()


def test_hook_callback_does_not_construct_or_start_a_timer(monkeypatch):
    class ForbiddenTimer:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("Timer constructed inside hook callback")

    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    monkeypatch.setattr(windows_input, "Timer", ForbiddenTimer)

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    hook.uninstall()


def test_elapsed_hold_is_ordered_before_up_when_dispatcher_is_delayed():
    user32 = FakeUser32()
    controller = Controller()
    hook = WindowsKeyboardHook(controller, hold_ms=0, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    worker_blocked = Event()
    release_worker = Event()

    def block_worker():
        worker_blocked.set()
        assert release_worker.wait(timeout=1)

    hook._dispatcher.submit(block_worker)
    assert worker_blocked.wait(timeout=1)
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    release_worker.set()
    hook.uninstall()

    assert controller.calls == ["down", "hold", "up"]


def test_text_injector_sends_utf16_key_pairs_without_using_clipboard():
    user32 = FakeUser32()

    WindowsTextInjector(user32=user32).type_text("A😀")

    count, inputs, struct_size = user32.SendInput.calls[0]
    assert count == 6
    assert struct_size == ctypes.sizeof(windows_input._INPUT)
    assert [item.ki.wScan for item in inputs] == [0x41, 0x41, 0xD83D, 0xD83D, 0xDE00, 0xDE00]
    assert [item.ki.dwFlags for item in inputs] == [0x0004, 0x0006] * 3
    assert all(item.ki.dwExtraInfo == INJECTED_MARKER for item in inputs)


def test_text_injector_does_not_call_send_input_for_empty_text():
    user32 = FakeUser32()

    WindowsTextInjector(user32=user32).type_text("")

    assert user32.SendInput.calls == []


def test_text_injector_raises_when_send_input_inserts_only_part_of_batch():
    user32 = FakeUser32()

    def insert_partially(_count, _inputs, _size):
        ctypes.set_last_error(5)
        return 1

    user32.SendInput.implementation = insert_partially

    with pytest.raises(OSError, match="SendInput") as caught:
        WindowsTextInjector(user32=user32).type_text("AB")

    assert caught.value.errno == 5


def test_foreground_window_returns_a_stable_testable_handle_token():
    """Fails if focus identity remains coupled to controller tests or UI automation."""
    user32 = FakeUser32()
    user32.GetForegroundWindow.implementation = lambda: 0xCAFE

    foreground = windows_input.WindowsForegroundWindow(user32=user32)

    assert foreground.current_token() == 0xCAFE
    user32.GetForegroundWindow.implementation = lambda: 0
    assert foreground.current_token() is None


def test_hook_captures_release_target_before_queued_up_handler_runs():
    """Fails if focus is sampled later by a delayed dispatcher worker."""
    class TargetController(Controller):
        def __init__(self):
            super().__init__()
            self.target = "editor"
            self.release_targets = []

        def capture_target(self):
            return self.target

        def space_up(self, release_target=None):
            self.release_targets.append(release_target)
            return super().space_up(release_target)

    controller = TargetController()
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    worker_blocked = Event()
    release_worker = Event()

    def block_worker():
        worker_blocked.set()
        assert release_worker.wait(timeout=1)

    hook._dispatcher.submit(block_worker)
    assert worker_blocked.wait(timeout=1)
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    controller.target = "chat"
    release_worker.set()
    hook._dispatcher.wait_idle()

    assert controller.release_targets == ["editor"]
    hook.uninstall()


@pytest.mark.parametrize(
    "down_message,up_message", [(0x0100, 0x0101), (0x0104, 0x0105)]
)
def test_hook_swallows_only_physical_space_and_ignores_repeat_down(
    down_message, up_message
):
    user32 = FakeUser32()
    controller = Controller()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, down_message, keyboard_event(0x20)) == 1
    assert call_hook(callback, down_message, keyboard_event(0x20)) == 1
    hold_dispatched = Event()
    hook._dispatcher.enqueue(
        time.monotonic(),
        lambda: (
            hook._dispatcher.submit(hook.hold_gate.fire_for_test),
            hook._dispatcher.submit(hold_dispatched.set),
        ),
    )
    assert hold_dispatched.wait(timeout=1)
    assert call_hook(callback, up_message, keyboard_event(0x20)) == 1

    hook.uninstall()
    assert controller.calls == ["down", "hold", "up"]
    assert user32.CallNextHookEx.calls == []


def test_hook_passes_an_unmatched_physical_space_up():
    user32 = FakeUser32()
    controller = Controller()
    hook = WindowsKeyboardHook(controller, hold_ms=300, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 77
    assert controller.calls == []
    assert len(user32.CallNextHookEx.calls) == 1
    hook.uninstall()


def test_busy_press_cannot_become_eligible_after_dispatcher_reaches_ready():
    """Fails if admission uses worker-time state instead of physical-event state."""
    class Recorder:
        def __init__(self):
            self.calls = []

        def start(self):
            self.calls.append("start")

    class Injector:
        def __init__(self):
            self.text = []

        def type_text(self, text):
            self.text.append(text)

    class Transcriber:
        def transcribe(self, _audio):
            return ""

    class View:
        def show(self, _state, _detail=None):
            pass

    recorder = Recorder()
    injector = Injector()
    controller = PushToTalkController(
        recorder, Transcriber(), injector, View(), lambda function: function()
    )
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    worker_blocked = Event()
    release_worker = Event()

    def block_worker():
        worker_blocked.set()
        assert release_worker.wait(timeout=1)

    hook._dispatcher.submit(block_worker)
    assert worker_blocked.wait(timeout=1)
    with controller._lock:
        controller.state = ControllerState.TRANSCRIBING

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    with controller._lock:
        controller.state = ControllerState.READY
    release_worker.set()
    hook._dispatcher.wait_idle()

    assert recorder.calls == []
    assert injector.text == []
    assert controller.state is ControllerState.READY
    hook.uninstall()


def test_hook_reports_admission_failure_and_passes_the_unclaimed_press_through():
    class FailingDownController(Controller):
        def space_down(self):
            self.calls.append("down")
            raise RuntimeError("down failed")

    user32 = FakeUser32()
    controller = FailingDownController()
    hook = WindowsKeyboardHook(controller, hold_ms=300, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    error_reported = Event()
    user32.PostThreadMessageW.implementation = (
        lambda *_args: (error_reported.set(), 1)[1]
    )
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 77
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 77
    assert error_reported.wait(timeout=1)
    hook.uninstall()
    assert controller.calls == ["down"]


def test_hook_key_up_does_not_wait_for_in_flight_controller_hold_work():
    class BlockingController(Controller):
        def __init__(self):
            super().__init__()
            self.lock = Lock()
            self.hold_started = Event()
            self.release_hold = Event()
            self.up_finished = Event()

        def hold_elapsed(self):
            with self.lock:
                self.calls.append("hold")
                self.hold_started.set()
                assert self.release_hold.wait(timeout=1)

        def space_up(self, _release_target=None):
            with self.lock:
                self.calls.append("up")
                self.up_finished.set()
                return True

    user32 = FakeUser32()
    controller = BlockingController()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    hold_thread = Thread(target=hook.hold_gate.fire_for_test)
    hold_thread.start()
    assert controller.hold_started.wait(timeout=1)

    hook_result = []
    up_thread = Thread(
        target=lambda: hook_result.append(
            call_hook(callback, 0x0101, keyboard_event(0x20))
        )
    )
    up_thread.start()
    try:
        up_thread.join(timeout=0.05)
        assert not up_thread.is_alive()
        assert hook_result == [1]
        assert not controller.up_finished.is_set()
    finally:
        controller.release_hold.set()
        hold_thread.join(timeout=1)
        up_thread.join(timeout=1)

    assert controller.up_finished.wait(timeout=1)
    assert controller.calls == ["down", "hold", "up"]
    hook.uninstall()


@pytest.mark.parametrize(
    ("message", "event"),
    [
        (0x0100, keyboard_event(0x41)),
        (0x0100, keyboard_event(0x20, extra_info=INJECTED_MARKER)),
        (0x0101, keyboard_event(0x20, extra_info=INJECTED_MARKER)),
        (0x0100, keyboard_event(0x20, flags=0x10)),
        (0x0101, keyboard_event(0x20, flags=0x10)),
        (0x0102, keyboard_event(0x20)),
    ],
)
def test_hook_passes_nonphysical_or_nonkey_events_to_next_hook(message, event):
    user32 = FakeUser32()
    controller = Controller()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, message, event) == 77
    assert controller.calls == []
    assert len(user32.CallNextHookEx.calls) == 1
    hook.uninstall()


def test_hook_passes_negative_hook_codes_without_reading_event():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert callback(-1, 0x0100, 0) == 77
    assert len(user32.CallNextHookEx.calls) == 1
    hook.uninstall()


def test_hook_passes_positive_nonaction_hook_codes():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, 0x0100, keyboard_event(0x20), code=1) == 77
    assert len(user32.CallNextHookEx.calls) == 1
    hook.uninstall()


def test_install_keeps_callback_alive_and_uninstall_is_idempotent():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(
        Controller(), hold_ms=300, user32=user32, module_handle=0x5678
    )

    hook.install()
    installed_callback = user32.SetWindowsHookExW.calls[0][1]
    assert len(user32.PeekMessageW.calls) == 1
    assert user32.SetWindowsHookExW.calls[0][2:] == (0x5678, 0)
    hook.install()
    assert hook.callback is installed_callback
    assert len(user32.SetWindowsHookExW.calls) == 1

    hook.uninstall()
    hook.uninstall()
    assert len(user32.UnhookWindowsHookEx.calls) == 1
    assert hook.callback is None


def test_install_and_uninstall_failures_are_visible():
    user32 = FakeUser32()

    def fail_install(*_args):
        ctypes.set_last_error(1428)
        return 0

    user32.SetWindowsHookExW.implementation = fail_install
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)

    with pytest.raises(OSError, match="SetWindowsHookExW") as install_error:
        hook.install()
    assert install_error.value.errno == 1428

    user32.SetWindowsHookExW.implementation = lambda *_args: 0x1234

    def fail_uninstall(_hook):
        ctypes.set_last_error(5)
        return 0

    user32.UnhookWindowsHookEx.implementation = fail_uninstall
    hook.install()
    with pytest.raises(OSError, match="UnhookWindowsHookEx") as uninstall_error:
        hook.uninstall()
    assert uninstall_error.value.errno == 5
    assert hook.callback is not None


def test_message_loop_translates_and_dispatches_until_quit():
    user32 = FakeUser32()
    results = iter((1, 1, 0))
    user32.GetMessageW.implementation = lambda *_args: next(results)
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)

    hook.run_message_loop()

    assert len(user32.GetMessageW.calls) == 3
    assert len(user32.TranslateMessage.calls) == 2
    assert len(user32.DispatchMessageW.calls) == 2


def test_message_loop_raises_on_get_message_error():
    user32 = FakeUser32()

    def fail(*_args):
        ctypes.set_last_error(87)
        return -1

    user32.GetMessageW.implementation = fail
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)

    with pytest.raises(OSError, match="GetMessageW") as caught:
        hook.run_message_loop()

    assert caught.value.errno == 87
    assert user32.TranslateMessage.calls == []
    assert user32.DispatchMessageW.calls == []


def test_installed_hook_message_loop_must_run_on_installing_thread():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)
    hook.install()
    errors = []

    def run_on_another_thread():
        try:
            hook.run_message_loop()
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=run_on_another_thread)
    thread.start()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "installing thread" in str(errors[0])
    assert user32.GetMessageW.calls == []
    hook.uninstall()


def test_callback_exception_is_reported_by_message_loop():
    class FailingController(Controller):
        def space_down(self):
            raise RuntimeError("controller failed")

    user32 = FakeUser32()
    error_reported = Event()
    user32.PostThreadMessageW.implementation = (
        lambda *_args: (error_reported.set(), 1)[1]
    )
    hook = WindowsKeyboardHook(FailingController(), hold_ms=300, user32=user32)
    hook.install()

    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 77
    assert error_reported.wait(timeout=1)
    assert user32.PostThreadMessageW.calls == [
        (get_native_id(), windows_input._WM_HOOK_ERROR, 0, 0)
    ]
    with pytest.raises(RuntimeError, match="hook callback failed") as caught:
        hook.run_message_loop()

    assert isinstance(caught.value.__cause__, RuntimeError)
    hook.uninstall()


def test_ctypes_callback_boundary_contains_reporting_and_chaining_failures():
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)
    hook.install()
    original_hook_proc = hook._hook_proc
    original_report = hook._report_callback_error
    original_call_next = hook._call_next

    def fail(name):
        raise RuntimeError(name)

    hook._hook_proc = lambda *_args: fail("hook")
    hook._report_callback_error = lambda _error: fail("report")
    hook._call_next = lambda *_args: fail("chain")
    try:
        assert hook._guarded_hook_proc(0, 0x0100, 0) == 0
    finally:
        hook._hook_proc = original_hook_proc
        hook._report_callback_error = original_report
        hook._call_next = original_call_next
        hook.uninstall()


def test_hold_exception_uses_the_same_visible_error_channel():
    class FailingHoldController(Controller):
        def hold_elapsed(self):
            raise RuntimeError("hold failed")

    user32 = FakeUser32()
    hook = WindowsKeyboardHook(
        FailingHoldController(), hold_ms=10_000, user32=user32
    )
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1

    error_reported = Event()
    user32.PostThreadMessageW.implementation = (
        lambda *_args: (error_reported.set(), 1)[1]
    )
    hook._dispatcher.enqueue(
        time.monotonic(),
        lambda: hook._dispatcher.submit(hook.hold_gate.fire_for_test),
    )
    assert error_reported.wait(timeout=1)
    with pytest.raises(RuntimeError, match="hook callback failed") as caught:
        hook.run_message_loop()

    assert str(caught.value.__cause__) == "hold failed"
    hook.uninstall()


def test_post_thread_message_failure_is_preserved_with_callback_error():
    class FailingController(Controller):
        def space_down(self):
            raise RuntimeError("controller failed")

    user32 = FakeUser32()

    def fail_to_wake(*_args):
        ctypes.set_last_error(1816)
        wake_failed.set()
        return 0

    wake_failed = Event()
    user32.PostThreadMessageW.implementation = fail_to_wake
    hook = WindowsKeyboardHook(FailingController(), hold_ms=300, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 77
    assert wake_failed.wait(timeout=1)
    with pytest.raises(RuntimeError, match="hook callback failed") as caught:
        hook.run_message_loop()

    assert "PostThreadMessageW failed" in str(caught.value.__cause__)
    hook.uninstall()


def test_hook_integrates_with_real_push_to_talk_controller_for_quick_tap():
    class Recorder:
        def start(self):
            pass

    class Injector:
        def __init__(self):
            self.text = []

        def type_text(self, text):
            self.text.append(text)

    class Transcriber:
        def transcribe(self, _audio):
            return ""

    class View:
        def show(self, _state, _detail=None):
            pass

    recorder = Recorder()
    injector = Injector()
    transcriber = Transcriber()
    view = View()
    controller = PushToTalkController(
        recorder, transcriber, injector, view, lambda function: function()
    )
    user32 = FakeUser32()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1
    hook.uninstall()
    assert injector.text == [" "]
