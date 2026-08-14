from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from threading import Condition, Lock, Timer, get_native_id
from typing import Callable, Protocol


INJECTED_MARKER = 0x50545401

WH_KEYBOARD_LL = 13
VK_SPACE = 0x20
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x10

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

_PM_NOREMOVE = 0x0000
_WM_HOOK_ERROR = 0x8001

_ULONG_PTR = wintypes.WPARAM
_LRESULT = ctypes.c_ssize_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = (
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    )


class _INPUT_VALUE(ctypes.Union):
    _fields_ = (
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    )


class _INPUT(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = (("type", wintypes.DWORD), ("value", _INPUT_VALUE))


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = (
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


_WINFUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_LOW_LEVEL_KEYBOARD_PROC = _WINFUNCTYPE(
    _LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
)


class _Controller(Protocol):
    def space_down(self) -> bool: ...

    def hold_elapsed(self) -> None: ...

    def space_up(self) -> bool: ...


def _load_user32():
    return ctypes.WinDLL("user32", use_last_error=True)


def _current_module_handle():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    ctypes.set_last_error(0)
    module_handle = kernel32.GetModuleHandleW(None)
    if not module_handle:
        raise _last_error("GetModuleHandleW")
    return module_handle


def _configure_user32(user32) -> None:
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    user32.SetWindowsHookExW.argtypes = (
        ctypes.c_int,
        _LOW_LEVEL_KEYBOARD_PROC,
        wintypes.HINSTANCE,
        wintypes.DWORD,
    )
    user32.SetWindowsHookExW.restype = wintypes.HANDLE
    user32.CallNextHookEx.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )
    user32.CallNextHookEx.restype = _LRESULT
    user32.UnhookWindowsHookEx.argtypes = (wintypes.HANDLE,)
    user32.UnhookWindowsHookEx.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = (
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    )
    user32.GetMessageW.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = (
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    )
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.PostThreadMessageW.argtypes = (
        wintypes.DWORD,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )
    user32.PostThreadMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
    user32.DispatchMessageW.restype = _LRESULT


def _last_error(function: str) -> OSError:
    return OSError(ctypes.get_last_error(), f"{function} failed")


@dataclass(frozen=True, slots=True)
class UnicodeEvent:
    scan: int
    key_up: bool
    extra_info: int = INJECTED_MARKER


def build_unicode_events(text: str) -> list[UnicodeEvent]:
    encoded = text.encode("utf-16-le")
    events: list[UnicodeEvent] = []
    for offset in range(0, len(encoded), 2):
        unit = int.from_bytes(encoded[offset : offset + 2], "little")
        events.extend((UnicodeEvent(unit, False), UnicodeEvent(unit, True)))
    return events


class HoldGate:
    def __init__(self, hold_ms: int, on_hold: Callable[[], None]):
        self.seconds = hold_ms / 1000
        self.on_hold = on_hold
        self._down = False
        self._fired = False
        self._generation = 0
        self._timer: Timer | None = None
        self._in_flight = 0
        self._after_idle: list[Callable[[], None]] = []
        self._condition = Condition()

    def key_down(self) -> None:
        with self._condition:
            if self._down:
                return
            self._down = True
            self._fired = False
            self._generation += 1
            generation = self._generation
            self._timer = Timer(self.seconds, self._fire, (generation,))
            self._timer.daemon = True
            self._timer.start()

    def _fire(self, generation: int) -> None:
        with self._condition:
            if not self._down or self._fired or generation != self._generation:
                return
            self._fired = True
            self._in_flight += 1
        try:
            self.on_hold()
        finally:
            self._finish_in_flight()

    def _finish_in_flight(self) -> None:
        callback_error: BaseException | None = None
        try:
            while True:
                with self._condition:
                    callbacks, self._after_idle = self._after_idle, []
                    if not callbacks:
                        break
                for callback in callbacks:
                    try:
                        callback()
                    except BaseException as exc:
                        if callback_error is None:
                            callback_error = exc
        finally:
            with self._condition:
                self._in_flight -= 1
                self._condition.notify_all()
        if callback_error is not None:
            raise callback_error

    def fire_for_test(self) -> None:
        with self._condition:
            generation = self._generation
        self._fire(generation)

    def key_up(self) -> None:
        with self._condition:
            self._down = False
            self._generation += 1
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def wait_for_idle(self) -> None:
        with self._condition:
            while self._in_flight:
                self._condition.wait()

    def defer_until_idle(self, callback: Callable[[], None]) -> bool:
        with self._condition:
            if not self._in_flight:
                return False
            self._after_idle.append(callback)
            return True


class WindowsTextInjector:
    def __init__(self, *, user32=None):
        self._user32 = user32 if user32 is not None else _load_user32()
        _configure_user32(self._user32)

    def type_text(self, text: str) -> None:
        events = build_unicode_events(text)
        if not events:
            return

        inputs = (_INPUT * len(events))()
        for index, event in enumerate(events):
            inputs[index].type = INPUT_KEYBOARD
            inputs[index].ki = _KEYBDINPUT(
                wVk=0,
                wScan=event.scan,
                dwFlags=KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if event.key_up else 0),
                time=0,
                dwExtraInfo=event.extra_info,
            )

        ctypes.set_last_error(0)
        inserted = self._user32.SendInput(len(inputs), inputs, ctypes.sizeof(_INPUT))
        if inserted != len(inputs):
            raise _last_error("SendInput")


class WindowsKeyboardHook:
    def __init__(
        self,
        controller: _Controller,
        hold_ms: int,
        *,
        user32=None,
        module_handle=None,
    ):
        uses_system_user32 = user32 is None
        self._controller = controller
        self._user32 = user32 if user32 is not None else _load_user32()
        _configure_user32(self._user32)
        self._module_handle = (
            _current_module_handle()
            if module_handle is None and uses_system_user32
            else module_handle
        )
        self.hold_gate = HoldGate(hold_ms, self._guarded_hold_elapsed)
        self._hook_handle = None
        self.callback = None
        self._space_is_down = False
        self._install_thread_id: int | None = None
        self._callback_error: BaseException | None = None
        self._error_lock = Lock()

    def install(self) -> None:
        if self._hook_handle is not None:
            return

        self._install_thread_id = get_native_id()
        message = wintypes.MSG()
        self._user32.PeekMessageW(
            ctypes.byref(message), None, 0, 0, _PM_NOREMOVE
        )
        callback = _LOW_LEVEL_KEYBOARD_PROC(self._guarded_hook_proc)
        ctypes.set_last_error(0)
        hook_handle = self._user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, callback, self._module_handle, 0
        )
        if not hook_handle:
            self._install_thread_id = None
            raise _last_error("SetWindowsHookExW")

        self.callback = callback
        self._hook_handle = hook_handle

    def uninstall(self) -> None:
        if self._hook_handle is None:
            return
        if self._install_thread_id != get_native_id():
            raise RuntimeError("hook must be uninstalled on the installing thread")

        space_was_down = self._space_is_down
        self.hold_gate.key_up()
        self.hold_gate.wait_for_idle()
        ctypes.set_last_error(0)
        if not self._user32.UnhookWindowsHookEx(self._hook_handle):
            if space_was_down:
                self.hold_gate.key_down()
            raise _last_error("UnhookWindowsHookEx")

        self._space_is_down = False
        self._hook_handle = None
        self.callback = None

    def _call_next(self, code: int, w_param: int, l_param: int) -> int:
        return self._user32.CallNextHookEx(
            self._hook_handle, code, w_param, l_param
        )

    def _guarded_hook_proc(self, code: int, w_param: int, l_param: int) -> int:
        try:
            return self._hook_proc(code, w_param, l_param)
        except BaseException as exc:
            self._report_callback_error(exc)
            return self._call_next(code, w_param, l_param)

    def _guarded_hold_elapsed(self) -> None:
        try:
            self._controller.hold_elapsed()
        except BaseException as exc:
            self._report_callback_error(exc)

    def _guarded_space_up(self) -> None:
        try:
            self._controller.space_up()
        except BaseException as exc:
            self._report_callback_error(exc)

    def _report_callback_error(self, error: BaseException) -> None:
        with self._error_lock:
            if self._callback_error is not None:
                return
            self._callback_error = error
            if self._install_thread_id is not None:
                ctypes.set_last_error(0)
                if not self._user32.PostThreadMessageW(
                    self._install_thread_id, _WM_HOOK_ERROR, 0, 0
                ):
                    self._callback_error = BaseExceptionGroup(
                        "PostThreadMessageW failed while reporting hook error",
                        [error, _last_error("PostThreadMessageW")],
                    )

    def _hook_proc(self, code: int, w_param: int, l_param: int) -> int:
        if code != 0 or not l_param:
            return self._call_next(code, w_param, l_param)

        event = ctypes.cast(
            l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)
        ).contents
        if (
            event.dwExtraInfo == INJECTED_MARKER
            or event.flags & LLKHF_INJECTED
            or event.vkCode != VK_SPACE
        ):
            return self._call_next(code, w_param, l_param)

        if w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
            if not self._space_is_down:
                self._controller.space_down()
                self.hold_gate.key_down()
                self._space_is_down = True
            return 1

        if w_param in (WM_KEYUP, WM_SYSKEYUP):
            if not self._space_is_down:
                return self._call_next(code, w_param, l_param)
            self.hold_gate.key_up()
            self._space_is_down = False
            if not self.hold_gate.defer_until_idle(self._guarded_space_up):
                self._controller.space_up()
            return 1

        return self._call_next(code, w_param, l_param)

    def _raise_callback_error(self) -> None:
        with self._error_lock:
            if self._callback_error is None:
                return
            error, self._callback_error = self._callback_error, None
        raise RuntimeError("low-level keyboard hook callback failed") from error

    def run_message_loop(self) -> None:
        if (
            self._hook_handle is not None
            and self._install_thread_id != get_native_id()
        ):
            raise RuntimeError(
                "installed hook message loop must run on the installing thread"
            )
        message = wintypes.MSG()
        while True:
            ctypes.set_last_error(0)
            result = self._user32.GetMessageW(
                ctypes.byref(message), None, 0, 0
            )
            if result == -1:
                raise _last_error("GetMessageW")
            self._raise_callback_error()
            if result == 0:
                return
            self._user32.TranslateMessage(ctypes.byref(message))
            self._user32.DispatchMessageW(ctypes.byref(message))
