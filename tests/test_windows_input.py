import ctypes

import pytest

from push_to_talk import windows_input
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

    def space_up(self):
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


def test_hook_swallows_only_physical_space_and_ignores_repeat_down():
    user32 = FakeUser32()
    controller = Controller()
    hook = WindowsKeyboardHook(controller, hold_ms=10_000, user32=user32)
    hook.install()
    callback = user32.SetWindowsHookExW.calls[0][1]

    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 1
    hook.hold_gate.fire_for_test()
    assert call_hook(callback, 0x0101, keyboard_event(0x20)) == 1

    assert controller.calls == ["down", "hold", "up"]
    assert user32.CallNextHookEx.calls == []
    hook.uninstall()


@pytest.mark.parametrize(
    ("message", "event"),
    [
        (0x0100, keyboard_event(0x41)),
        (0x0100, keyboard_event(0x20, extra_info=INJECTED_MARKER)),
        (0x0100, keyboard_event(0x20, flags=0x10)),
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
    user32.SetWindowsHookExW.implementation = lambda *_args: 0
    ctypes.set_last_error(1428)
    hook = WindowsKeyboardHook(Controller(), hold_ms=300, user32=user32)

    with pytest.raises(OSError, match="SetWindowsHookExW"):
        hook.install()

    user32.SetWindowsHookExW.implementation = lambda *_args: 0x1234
    user32.UnhookWindowsHookEx.implementation = lambda _hook: 0
    hook.install()
    ctypes.set_last_error(5)
    with pytest.raises(OSError, match="UnhookWindowsHookEx"):
        hook.uninstall()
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


def test_callback_exception_is_reported_by_message_loop():
    class FailingController(Controller):
        def space_down(self):
            raise RuntimeError("controller failed")

    user32 = FakeUser32()
    hook = WindowsKeyboardHook(FailingController(), hold_ms=300, user32=user32)
    hook.install()

    callback = user32.SetWindowsHookExW.calls[0][1]
    assert call_hook(callback, 0x0100, keyboard_event(0x20)) == 77
    with pytest.raises(RuntimeError, match="hook callback failed") as caught:
        hook.run_message_loop()

    assert isinstance(caught.value.__cause__, RuntimeError)
    hook.uninstall()
