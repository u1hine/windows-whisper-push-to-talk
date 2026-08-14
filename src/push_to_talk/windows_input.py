from __future__ import annotations

import ctypes
import heapq
import itertools
import time
from ctypes import wintypes
from dataclasses import dataclass
from queue import Empty, Queue, SimpleQueue
from threading import Condition, Event, Lock, Thread, Timer, get_native_id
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

    def capture_target(self) -> object | None: ...

    def space_up(self, release_target: object | None) -> bool: ...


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
    user32.GetForegroundWindow.argtypes = ()
    user32.GetForegroundWindow.restype = wintypes.HWND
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
    def __init__(
        self,
        hold_ms: int,
        on_hold: Callable[[], None],
        *,
        schedule: Callable[[float, Callable[[], None]], object] | None = None,
    ):
        self.seconds = hold_ms / 1000
        self.on_hold = on_hold
        self._schedule = schedule or self._schedule_timer
        self._down = False
        self._fired_generation: int | None = None
        self._elapsed_generations: set[int] = set()
        self._generation = 0
        self._timer: object | None = None
        self._in_flight = 0
        self._after_idle: list[Callable[[], None]] = []
        self._condition = Condition()

    def key_down(self, started_at: float | None = None) -> None:
        with self._condition:
            if self._down:
                return
            self._down = True
            self._fired_generation = None
            self._generation += 1
            generation = self._generation
            pressed_at = time.monotonic() if started_at is None else started_at
            deadline = pressed_at + self.seconds
            self._timer = self._schedule(
                deadline, lambda: self._fire(generation)
            )

    @staticmethod
    def _schedule_timer(deadline: float, callback: Callable[[], None]):
        timer = Timer(max(0, deadline - time.monotonic()), callback)
        timer.daemon = True
        timer.start()
        return timer

    def _fire(self, generation: int) -> None:
        with self._condition:
            active = self._down and generation == self._generation
            elapsed = generation in self._elapsed_generations
            if (
                (not active and not elapsed)
                or generation == self._fired_generation
            ):
                return
            self._elapsed_generations.discard(generation)
            self._fired_generation = generation
            self._in_flight += 1
        try:
            self.on_hold()
        finally:
            self._finish_in_flight()

    def _finish_in_flight(self) -> None:
        with self._condition:
            self._in_flight -= 1
            if self._in_flight:
                self._condition.notify_all()
                return
            callbacks, self._after_idle = self._after_idle, []
            self._condition.notify_all()

        callback_error: BaseException | None = None
        for callback in callbacks:
            try:
                callback()
            except BaseException as exc:
                if callback_error is None:
                    callback_error = exc
        if callback_error is not None:
            raise callback_error

    def fire_for_test(self) -> None:
        with self._condition:
            generation = self._generation
        self._fire(generation)

    def key_up(self) -> None:
        with self._condition:
            generation = self._generation
            timer = self._timer
            cancelled = True if timer is None else timer.cancel()
            if cancelled is False:
                self._elapsed_generations.add(generation)
            self._down = False
            self._timer = None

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


class _DispatchHandle:
    __slots__ = ("cancelled", "dispatched", "due")

    def __init__(self, due: float):
        self.cancelled = False
        self.dispatched = False
        self.due = due

    def cancel(self) -> bool:
        if self.dispatched:
            return False
        self.cancelled = True
        return True


class _Dispatcher:
    def __init__(self, on_error: Callable[[BaseException], None]):
        self._on_error = on_error
        self._queue: list[tuple[float, int, _DispatchHandle, Callable[[], None]]] = []
        self._commands: SimpleQueue[tuple[float, Callable[[], None]] | object] = (
            SimpleQueue()
        )
        self._ready: Queue[Callable[[], None] | object] = Queue()
        self._sequence = itertools.count()
        self._stop = object()
        self._scheduler_thread = Thread(
            target=self._schedule_loop,
            name="push-to-talk-windows-scheduler",
            daemon=True,
        )
        self._worker_thread = Thread(
            target=self._work_loop,
            name="push-to-talk-windows-dispatcher",
            daemon=True,
        )
        self._scheduler_thread.start()
        self._worker_thread.start()

    def submit(self, callback: Callable[[], None]) -> _DispatchHandle:
        handle = _DispatchHandle(time.monotonic())
        handle.dispatched = True
        self._ready.put(callback)
        return handle

    def enqueue(
        self, occurred_at: float, callback: Callable[[], None]
    ) -> None:
        self._commands.put((occurred_at, callback))

    def call_at(
        self, due: float, callback: Callable[[], None]
    ) -> _DispatchHandle:
        handle = _DispatchHandle(due)
        heapq.heappush(
            self._queue,
            (due, next(self._sequence), handle, callback),
        )
        return handle

    def wait_idle(self) -> None:
        completed = Event()
        self.enqueue(time.monotonic(), completed.set)
        completed.wait()
        self._ready.join()

    def close(self) -> None:
        self.wait_idle()
        self._commands.put(self._stop)
        self._scheduler_thread.join()
        self._ready.put(self._stop)
        self._worker_thread.join()

    def _schedule_loop(self) -> None:
        while True:
            timeout = self._next_timeout()
            try:
                command = self._commands.get(timeout=timeout)
            except Empty:
                self._promote_due(time.monotonic())
                continue
            if command is self._stop:
                return
            occurred_at, callback = command
            self._promote_due(occurred_at)
            try:
                callback()
            except BaseException as exc:
                self._safe_report(exc)

    def _work_loop(self) -> None:
        while True:
            callback = self._ready.get()
            try:
                if callback is self._stop:
                    return
                callback()
            except BaseException as exc:
                self._safe_report(exc)
            finally:
                self._ready.task_done()

    def _next_timeout(self) -> float | None:
        while self._queue and self._queue[0][2].cancelled:
            heapq.heappop(self._queue)
        if not self._queue:
            return None
        return max(0, self._queue[0][0] - time.monotonic())

    def _promote_due(self, now: float) -> None:
        while self._queue and self._queue[0][0] <= now:
            _due, _sequence, handle, callback = heapq.heappop(self._queue)
            if handle.cancelled:
                continue
            handle.dispatched = True
            self._ready.put(callback)

    def _safe_report(self, error: BaseException) -> None:
        try:
            self._on_error(error)
        except BaseException:
            pass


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


class WindowsForegroundWindow:
    """Expose the current foreground HWND as an opaque, comparable token."""

    def __init__(self, *, user32=None):
        self._user32 = user32 if user32 is not None else _load_user32()
        _configure_user32(self._user32)

    def current_token(self) -> int | None:
        handle = self._user32.GetForegroundWindow()
        return int(handle) if handle else None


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
        self._hold_ms = hold_ms
        self.hold_gate: HoldGate | None = None
        self._dispatcher: _Dispatcher | None = None
        self._hook_handle = None
        self.callback = None
        self._space_is_down = False
        self._press_accepted = False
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
        dispatcher = _Dispatcher(self._best_effort_report)
        self._dispatcher = dispatcher
        self.hold_gate = HoldGate(
            self._hold_ms,
            self._guarded_hold_elapsed,
            schedule=dispatcher.call_at,
        )
        callback = _LOW_LEVEL_KEYBOARD_PROC(self._guarded_hook_proc)
        ctypes.set_last_error(0)
        hook_handle = self._user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, callback, self._module_handle, 0
        )
        if not hook_handle:
            dispatcher.close()
            self._dispatcher = None
            self.hold_gate = None
            self._install_thread_id = None
            raise _last_error("SetWindowsHookExW")

        self.callback = callback
        self._hook_handle = hook_handle

    def uninstall(self) -> None:
        if self._hook_handle is None:
            return
        if self._install_thread_id != get_native_id():
            raise RuntimeError("hook must be uninstalled on the installing thread")

        finish_accepted_press = self._space_is_down and self._press_accepted
        dispatcher = self._dispatcher
        if self.hold_gate is None or dispatcher is None:
            raise RuntimeError("installed hook dispatcher is unavailable")
        ctypes.set_last_error(0)
        if not self._user32.UnhookWindowsHookEx(self._hook_handle):
            raise _last_error("UnhookWindowsHookEx")

        self._space_is_down = False
        self._press_accepted = False
        if finish_accepted_press:
            release_target = self._controller.capture_target()
            dispatcher.enqueue(
                time.monotonic(),
                lambda: self._finish_press(release_target),
            )
        dispatcher.close()
        self._hook_handle = None
        self.callback = None
        self._dispatcher = None

    def _call_next(self, code: int, w_param: int, l_param: int) -> int:
        return self._user32.CallNextHookEx(
            self._hook_handle, code, w_param, l_param
        )

    def _guarded_hook_proc(self, code: int, w_param: int, l_param: int) -> int:
        try:
            try:
                return self._hook_proc(code, w_param, l_param)
            except BaseException as exc:
                self._best_effort_report(exc)
                try:
                    return self._call_next(code, w_param, l_param)
                except BaseException as chain_error:
                    self._best_effort_report(
                        BaseExceptionGroup(
                            "hook processing and CallNextHookEx failed",
                            [exc, chain_error],
                        )
                    )
                    return 0
        except BaseException:
            return 0

    def _best_effort_report(self, error: BaseException) -> None:
        try:
            self._report_callback_error(error)
        except BaseException:
            pass

    def _guarded_hold_elapsed(self) -> None:
        try:
            self._controller.hold_elapsed()
        except BaseException as exc:
            self._report_callback_error(exc)

    def _guarded_space_up(self, release_target: object | None) -> None:
        try:
            self._controller.space_up(release_target)
        except BaseException as exc:
            self._report_callback_error(exc)

    def _begin_press(self, occurred_at: float) -> None:
        hold_gate = self.hold_gate
        if hold_gate is None:
            raise RuntimeError("keyboard hook dispatcher is unavailable")
        hold_gate.key_down(occurred_at)

    def _finish_press(self, release_target: object | None) -> None:
        dispatcher = self._dispatcher
        hold_gate = self.hold_gate
        if dispatcher is None or hold_gate is None:
            raise RuntimeError("keyboard hook dispatcher is unavailable")
        hold_gate.key_up()
        dispatcher.submit(lambda: self._guarded_space_up(release_target))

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
                dispatcher = self._dispatcher
                if dispatcher is None:
                    raise RuntimeError("keyboard hook dispatcher is unavailable")
                occurred_at = time.monotonic()
                accepted = self._controller.space_down()
                self._space_is_down = True
                self._press_accepted = accepted
                if accepted:
                    dispatcher.enqueue(
                        occurred_at,
                        lambda: self._begin_press(occurred_at),
                    )
            return 1

        if w_param in (WM_KEYUP, WM_SYSKEYUP):
            if not self._space_is_down:
                return self._call_next(code, w_param, l_param)
            dispatcher = self._dispatcher
            if dispatcher is None:
                raise RuntimeError("keyboard hook dispatcher is unavailable")
            press_accepted = self._press_accepted
            self._space_is_down = False
            self._press_accepted = False
            if press_accepted:
                release_target = self._controller.capture_target()
                dispatcher.enqueue(
                    time.monotonic(),
                    lambda: self._finish_press(release_target),
                )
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
