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
            self.recorder.start()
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
            audio = self.recorder.stop()
            self.state = ControllerState.TRANSCRIBING
        self.submit(lambda: self._transcribe(audio))
        return True

    def _transcribe(self, audio: np.ndarray) -> None:
        try:
            self.view.show("正在识别")
            text = self.transcriber.transcribe(audio).strip()
            if text:
                self.injector.type_text(text)
            self.view.show("准备就绪", text or "未识别到文字")
        except Exception as exc:
            self.view.show("错误", str(exc))
        finally:
            with self._lock:
                self.state = ControllerState.READY

    def close(self) -> None:
        with self._lock:
            self.state = ControllerState.STOPPING
            if hasattr(self.recorder, "close"):
                self.recorder.close()
