from __future__ import annotations

from enum import Enum, auto
from threading import RLock
from typing import Callable, Protocol

import numpy as np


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


class PushToTalkController:
    def __init__(
        self,
        recorder: Recorder,
        transcriber: Transcriber,
        injector: Injector,
        view: StatusView,
        submit: Callable[[Callable[[], None]], object],
    ):
        self.recorder = recorder
        self.transcriber = transcriber
        self.injector = injector
        self.view = view
        self.submit = submit
        self.state = ControllerState.READY
        self._lock = RLock()

    def space_down(self) -> bool:
        with self._lock:
            if self.state is ControllerState.READY:
                self.state = ControllerState.PENDING
            return True

    def hold_elapsed(self) -> None:
        with self._lock:
            if self.state is not ControllerState.PENDING:
                return
            try:
                self.recorder.start()
            except Exception as exc:
                self.state = ControllerState.READY
                self.view.show("错误", str(exc))
                return
            self.state = ControllerState.RECORDING
            self.view.show("录音中")

    def space_up(self) -> bool:
        with self._lock:
            if self.state is ControllerState.PENDING:
                self.state = ControllerState.READY
                self.injector.type_text(" ")
                return True
            if self.state is not ControllerState.RECORDING:
                return True
            self.state = ControllerState.TRANSCRIBING
        try:
            self.submit(self._stop_and_transcribe)
        except Exception as exc:
            cleanup_errors: list[str] = []
            recorder_released = False
            try:
                self.recorder.stop()
                recorder_released = True
            except Exception as stop_error:
                cleanup_errors.append(str(stop_error))
                close = getattr(self.recorder, "close", None)
                if close is None:
                    cleanup_errors.append("recorder 未提供 close()")
                else:
                    try:
                        close()
                        recorder_released = True
                    except Exception as close_error:
                        cleanup_errors.append(str(close_error))
            with self._lock:
                if not recorder_released:
                    self.state = ControllerState.STOPPING
                elif self.state is ControllerState.TRANSCRIBING:
                    self.state = ControllerState.READY
            detail = str(exc)
            failures = "; ".join(cleanup_errors)
            if not recorder_released:
                detail = (
                    f"{detail}；致命清理错误："
                    f"无法确认录音资源已释放（{failures}）"
                )
            elif cleanup_errors:
                detail = f"{detail}；录音清理失败：{failures}"
            self.view.show("错误", detail)
        return True

    def _stop_and_transcribe(self) -> None:
        try:
            audio = self.recorder.stop()
            with self._lock:
                if self.state is ControllerState.STOPPING:
                    return
            self._transcribe(audio)
        except Exception as exc:
            self.view.show("错误", str(exc))
        finally:
            with self._lock:
                if self.state is ControllerState.TRANSCRIBING:
                    self.state = ControllerState.READY

    def _transcribe(self, audio: np.ndarray) -> None:
        text = ""
        try:
            self.view.show("正在识别")
            text = self.transcriber.transcribe(audio).strip()
            with self._lock:
                if self.state is ControllerState.STOPPING:
                    return
                if text:
                    self.injector.type_text(text)
                self.view.show("准备就绪", text or "未识别到文字")
        except Exception as exc:
            detail = str(exc)
            if text:
                detail = f"{detail}；识别结果：{text}"
            self.view.show("错误", detail)

    def begin_stopping(self) -> None:
        """Prevent new work and suppress results during application shutdown."""
        with self._lock:
            self.state = ControllerState.STOPPING

    def close(self) -> None:
        self.begin_stopping()
        if hasattr(self.recorder, "close"):
            self.recorder.close()
