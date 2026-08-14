from __future__ import annotations

from enum import Enum, auto
from threading import RLock
from typing import Callable, Protocol

import numpy as np

from push_to_talk.errors import format_error


class ControllerState(Enum):
    READY = auto()
    PENDING = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    STOPPING = auto()


class Recorder(Protocol):
    def start(self) -> None: ...

    def stop(self) -> np.ndarray: ...


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str: ...


class Injector(Protocol):
    def type_text(self, text: str) -> None: ...


class StatusView(Protocol):
    def show(self, state: str, detail: str | None = None) -> None: ...


class ForegroundWindow(Protocol):
    def current_token(self) -> object | None: ...


class _StableForegroundWindow:
    def __init__(self) -> None:
        self._token = object()

    def current_token(self) -> object:
        return self._token


_CAPTURE_ON_RELEASE = object()


class PushToTalkController:
    def __init__(
        self,
        recorder: Recorder,
        transcriber: Transcriber,
        injector: Injector,
        view: StatusView,
        submit: Callable[[Callable[[], None]], object],
        *,
        foreground: ForegroundWindow | None = None,
    ):
        self.recorder = recorder
        self.transcriber = transcriber
        self.injector = injector
        self.view = view
        self.submit = submit
        self.foreground = foreground or _StableForegroundWindow()
        self.state = ControllerState.READY
        self._lock = RLock()

    def space_down(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.state is ControllerState.READY:
                self.state = ControllerState.PENDING
                return True
            return False
        finally:
            self._lock.release()

    def hold_elapsed(self) -> None:
        with self._lock:
            if self.state is not ControllerState.PENDING:
                return
            try:
                self.recorder.start()
            except Exception as exc:
                released, cleanup_errors = self._ensure_recorder_released()
                self.state = (
                    ControllerState.READY if released else ControllerState.STOPPING
                )
                self.view.show(
                    "错误",
                    self._cleanup_detail(format_error(exc), cleanup_errors, released),
                )
                return
            self.state = ControllerState.RECORDING
            self.view.show("录音中")

    def capture_target(self) -> object | None:
        """Capture the foreground identity at the physical release boundary."""
        return self.foreground.current_token()

    def space_up(self, release_target: object = _CAPTURE_ON_RELEASE) -> bool:
        with self._lock:
            if self.state is ControllerState.PENDING:
                self.state = ControllerState.READY
                self.injector.type_text(" ")
                return True
            if self.state is not ControllerState.RECORDING:
                return True
            if release_target is _CAPTURE_ON_RELEASE:
                release_target = self.capture_target()
            self.state = ControllerState.TRANSCRIBING
        try:
            self.submit(lambda: self._stop_and_transcribe(release_target))
        except Exception as exc:
            cleanup_errors: list[BaseException] = []
            recorder_released = False
            try:
                self.recorder.stop()
                reported = self._reported_release_state()
                recorder_released = True if reported is None else reported
            except Exception as stop_error:
                cleanup_errors.append(stop_error)
                recorder_released, close_errors = self._ensure_recorder_released()
                cleanup_errors.extend(close_errors)
            with self._lock:
                if not recorder_released:
                    self.state = ControllerState.STOPPING
                elif self.state is ControllerState.TRANSCRIBING:
                    self.state = ControllerState.READY
            detail = format_error(exc)
            failures = "; ".join(
                format_error(error, include_implicit_context=False)
                for error in cleanup_errors
            )
            if not recorder_released:
                detail = (
                    f"{detail}；致命清理错误："
                    f"无法确认录音资源已释放（{failures}）"
                )
            elif cleanup_errors:
                detail = f"{detail}；录音清理失败：{failures}"
            self.view.show("错误", detail)
        return True

    def _stop_and_transcribe(self, release_target: object | None) -> None:
        try:
            audio = self.recorder.stop()
            reported = self._reported_release_state()
            if reported is False:
                raise RuntimeError("录音流停止后仍未确认释放")
        except Exception as exc:
            released, cleanup_errors = self._ensure_recorder_released()
            with self._lock:
                if not released:
                    self.state = ControllerState.STOPPING
                elif self.state is ControllerState.TRANSCRIBING:
                    self.state = ControllerState.READY
            self.view.show(
                "错误",
                self._cleanup_detail(format_error(exc), cleanup_errors, released),
            )
            return

        try:
            with self._lock:
                if self.state is ControllerState.STOPPING:
                    return
            self._transcribe(audio, release_target)
        finally:
            with self._lock:
                if self.state is ControllerState.TRANSCRIBING:
                    self.state = ControllerState.READY

    def _transcribe(self, audio: np.ndarray, release_target: object | None) -> None:
        text = ""
        try:
            self.view.show("正在识别")
            text = self.transcriber.transcribe(audio).strip()
            with self._lock:
                if self.state is ControllerState.STOPPING:
                    return
                if text:
                    if (
                        release_target is None
                        or self.foreground.current_token() != release_target
                    ):
                        self.view.show(
                            "准备就绪",
                            f"焦点已变化，未自动输入；识别结果：{text}",
                        )
                        return
                    self.injector.type_text(text)
                self.view.show("准备就绪", text or "未识别到文字")
        except Exception as exc:
            detail = format_error(exc)
            if text:
                detail = f"{detail}；识别结果：{text}"
            self.view.show("错误", detail)

    def _reported_release_state(self) -> bool | None:
        released = getattr(self.recorder, "is_released", None)
        return released if isinstance(released, bool) else None

    def _ensure_recorder_released(self) -> tuple[bool, list[BaseException]]:
        reported = self._reported_release_state()
        if reported is True:
            return True, []

        close = getattr(self.recorder, "close", None)
        if close is None:
            return False, [RuntimeError("recorder 未提供 close()")]
        try:
            close()
        except BaseException as close_error:
            return False, [close_error]

        reported = self._reported_release_state()
        return (True if reported is None else reported), []

    @staticmethod
    def _cleanup_detail(
        primary: str, cleanup_errors: list[BaseException], released: bool
    ) -> str:
        failures = "; ".join(
            format_error(error, include_implicit_context=False)
            for error in cleanup_errors
        )
        if not released:
            reason = failures or "recorder 报告录音资源仍未释放"
            return f"{primary}；致命清理错误：无法确认录音资源已释放（{reason}）"
        if cleanup_errors:
            return f"{primary}；录音清理失败：{failures}"
        return primary

    def begin_stopping(self) -> None:
        """Prevent new work and suppress results during application shutdown."""
        with self._lock:
            self.state = ControllerState.STOPPING

    def close(self) -> None:
        self.begin_stopping()
        if hasattr(self.recorder, "close"):
            self.recorder.close()
