from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from threading import Lock, get_native_id
from typing import Any

import sounddevice as sd

from push_to_talk.audio import AudioRecorder, list_input_devices
from push_to_talk.config import AppConfig, parse_args
from push_to_talk.controller import PushToTalkController
from push_to_talk.status import ConsoleStatusView
from push_to_talk.transcriber import WhisperTranscriber
from push_to_talk.windows_input import (
    WindowsForegroundWindow,
    WindowsKeyboardHook,
    WindowsTextInjector,
)


_WM_QUIT = 0x0012
_SUPPORTED_CONSOLE_EVENTS = frozenset({0, 1, 2, 5, 6})
_WINFUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_CONSOLE_HANDLER_ROUTINE = _WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)


def _last_error(function: str) -> OSError:
    return OSError(ctypes.get_last_error(), f"{function} failed")


def _format_error(
    error: BaseException, seen: set[int] | None = None
) -> str:
    seen = set() if seen is None else seen
    identity = id(error)
    if identity in seen:
        return "（异常链循环）"
    seen.add(identity)

    if isinstance(error, BaseExceptionGroup):
        details = "; ".join(_format_error(item, seen) for item in error.exceptions)
        message = f"{error.message}：{details}"
    else:
        message = str(error)

    cause = error.__cause__
    if cause is None and not error.__suppress_context__:
        cause = error.__context__
    if cause is not None and id(cause) not in seen:
        message = f"{message}；原因：{_format_error(cause, seen)}"
    return message


class WindowsConsoleQuitHandler:
    """Turn console shutdown notifications into a message-loop exit request."""

    def __init__(self, *, kernel32=None, user32=None) -> None:
        self._kernel32 = kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)
        self._user32 = user32 or ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32.SetConsoleCtrlHandler.argtypes = (
            _CONSOLE_HANDLER_ROUTINE,
            wintypes.BOOL,
        )
        self._kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
        self._user32.PostThreadMessageW.argtypes = (
            wintypes.DWORD,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )
        self._user32.PostThreadMessageW.restype = wintypes.BOOL
        self._thread_id: int | None = None
        self._installed = False
        self.callback = _CONSOLE_HANDLER_ROUTINE(self._handle)

    def install(self, thread_id: int) -> None:
        if self._installed:
            return
        self._thread_id = thread_id
        ctypes.set_last_error(0)
        if not self._kernel32.SetConsoleCtrlHandler(self.callback, True):
            self._thread_id = None
            raise _last_error("SetConsoleCtrlHandler")
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        ctypes.set_last_error(0)
        if not self._kernel32.SetConsoleCtrlHandler(self.callback, False):
            raise _last_error("SetConsoleCtrlHandler")
        self._installed = False
        self._thread_id = None

    def _handle(self, event: int) -> bool:
        thread_id = self._thread_id
        if event not in _SUPPORTED_CONSOLE_EVENTS or thread_id is None:
            return False
        try:
            return bool(
                self._user32.PostThreadMessageW(thread_id, _WM_QUIT, 0, 0)
            )
        except BaseException:
            return False


class RunningApp:
    def __init__(
        self,
        *,
        controller: Any,
        hook: Any,
        recorder: Any,
        executor: Any,
        view: Any,
        console_handler: Any,
    ) -> None:
        self.controller = controller
        self.hook = hook
        self.recorder = recorder
        self.executor = executor
        self.view = view
        self.console_handler = console_handler
        self._close_lock = Lock()
        self._closed = False
        self._run_started = False
        self._run_thread_id: int | None = None

    def run(self) -> None:
        with self._close_lock:
            if self._closed:
                raise RuntimeError("application is closed")
            if self._run_started:
                raise RuntimeError("application has already been run")
            self._run_started = True
            self._run_thread_id = get_native_id()
        self.hook.install()
        self.console_handler.install(self._run_thread_id)
        self.view.show("准备就绪")
        self.hook.run_message_loop()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return

            errors: list[BaseException] = []
            cleanup = (
                self.controller.begin_stopping,
                self.hook.uninstall,
                self.recorder.close,
                lambda: self.executor.shutdown(wait=True, cancel_futures=True),
                self.console_handler.uninstall,
            )
            for operation in cleanup:
                try:
                    operation()
                except BaseException as exc:
                    errors.append(exc)

            if errors:
                raise BaseExceptionGroup("应用清理失败", errors)
            self._closed = True


def _microphone_error(error: BaseException) -> RuntimeError:
    try:
        devices = list_input_devices()
        available = "\n".join(devices) if devices else "（未检测到可用输入设备）"
    except Exception as list_error:
        available = f"（无法列出输入设备：{list_error}）"
    return RuntimeError(f"麦克风不可用：{error}\n可用输入设备：\n{available}")


def build_app(config: AppConfig) -> RunningApp:
    view = ConsoleStatusView()
    view.show("正在加载模型")
    recorder = AudioRecorder(config.input_device)
    executor: ThreadPoolExecutor | None = None
    try:
        try:
            sd.check_input_settings(
                device=config.input_device,
                channels=1,
                samplerate=16000,
            )
        except Exception as exc:
            raise _microphone_error(exc) from exc

        transcriber = WhisperTranscriber(config.model, config.device)
        transcriber.load()
        if config.device == "auto" and transcriber.selected_device == "cpu":
            fallback_reason = transcriber.fallback_reason
            if fallback_reason:
                view.show("CUDA 加载失败，已回退 CPU", fallback_reason)
            else:
                view.show("CPU 模式可能较慢")

        executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="transcriber",
        )
        injector = WindowsTextInjector()
        foreground = WindowsForegroundWindow()
        controller = PushToTalkController(
            recorder,
            transcriber,
            injector,
            view,
            executor.submit,
            foreground=foreground,
        )
        hook = WindowsKeyboardHook(controller, config.hold_ms)
        console_handler = WindowsConsoleQuitHandler()
        return RunningApp(
            controller=controller,
            hook=hook,
            recorder=recorder,
            executor=executor,
            view=view,
            console_handler=console_handler,
        )
    except BaseException as construction_error:
        cleanup_errors: list[BaseException] = []
        cleanup: list[Callable[[], object]] = [recorder.close]
        if executor is not None:
            cleanup.append(
                lambda: executor.shutdown(wait=True, cancel_futures=True)
            )
        for operation in cleanup:
            try:
                operation()
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            raise construction_error from BaseExceptionGroup(
                "应用构造失败后的清理错误", cleanup_errors
            )
        raise


def main(
    argv: Sequence[str] | None = None,
    app_factory: Callable[[AppConfig], RunningApp] = build_app,
) -> int:
    app = None
    exit_code = 0
    failure_stage = "启动"
    try:
        app = app_factory(parse_args(None if argv is None else list(argv)))
        failure_stage = "运行"
        app.run()
    except KeyboardInterrupt:
        exit_code = 0
    except Exception as exc:
        print(f"{failure_stage}失败：{_format_error(exc)}", file=sys.stderr)
        exit_code = 1
    finally:
        if app is not None:
            try:
                app.close()
            except BaseException as exc:
                print(f"清理失败：{_format_error(exc)}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
