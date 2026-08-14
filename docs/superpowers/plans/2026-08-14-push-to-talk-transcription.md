# Push-to-Talk Transcription Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Windows command-line utility that treats a quick space tap as a normal space and a 300 ms hold as push-to-talk, transcribing local microphone audio with cached Whisper Base and typing Chinese text at the focused cursor.

**Architecture:** A state-machine controller coordinates narrow adapters for recording, transcription, keyboard hooking, Unicode injection, and console status. Windows and ML dependencies stay behind interfaces so controller behavior is tested without a real keyboard, microphone, or model; the command-line composition root owns startup and cleanup.

**Tech Stack:** Python 3.14.7, PyTorch 2.13, Transformers 5.15, NumPy 2.5, SoundDevice 0.5, Windows `ctypes`, PyTest 9.1

## Global Constraints

- Support Windows 64-bit and Python 3.14.7.
- Resolve `openai/whisper-base` exclusively from the Hugging Face local cache; never download a model.
- Transcribe Chinese with `task="transcribe"`; do not translate.
- Record 16 kHz mono floating-point audio.
- Default hold threshold is exactly 300 milliseconds.
- Prefer CUDA and fall back to CPU with a visible console warning.
- Inject text through Unicode `SendInput`; never read or modify the clipboard.
- At most one recording/transcription workflow may run at once.
- Ctrl+C and console shutdown must release the keyboard hook and audio stream.

## File Map

- `pyproject.toml`: package metadata, runtime dependencies, pytest configuration, and console entry point.
- `.gitignore`: virtual environment, caches, build output, and local recordings.
- `src/push_to_talk/__init__.py`: package version.
- `src/push_to_talk/config.py`: validated command-line configuration.
- `src/push_to_talk/controller.py`: push-to-talk state machine and dependency protocols.
- `src/push_to_talk/audio.py`: SoundDevice microphone recorder.
- `src/push_to_talk/transcriber.py`: cached Whisper loading and transcription.
- `src/push_to_talk/windows_input.py`: low-level keyboard hook and Unicode `SendInput` adapter.
- `src/push_to_talk/status.py`: console status output.
- `src/push_to_talk/main.py`: dependency composition, Windows message loop, and cleanup.
- `tests/`: unit and integration tests matching the modules above.
- `README.md`: installation, usage, options, troubleshooting, and manual acceptance steps.

---

### Task 1: Project Skeleton and Validated Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/push_to_talk/__init__.py`
- Create: `src/push_to_talk/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: command-line argument sequence `list[str] | None`.
- Produces: `AppConfig(hold_ms: int, model: str, device: str, input_device: int | None)` and `parse_args(argv: list[str] | None = None) -> AppConfig`.

- [ ] **Step 1: Add packaging and write failing configuration tests**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "push-to-talk-transcription"
version = "0.1.0"
requires-python = ">=3.14,<3.15"
dependencies = [
  "numpy>=2.5,<3",
  "sounddevice>=0.5,<0.6",
  "torch>=2.13,<2.14",
  "transformers>=5.15,<6",
]

[project.optional-dependencies]
test = ["pytest>=9.1,<10"]

[project.scripts]
push-to-talk = "push_to_talk.main:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

```python
# tests/test_config.py
import pytest
from push_to_talk.config import AppConfig, parse_args

def test_defaults_are_safe_and_local():
    assert parse_args([]) == AppConfig(300, "openai/whisper-base", "auto", None)

def test_options_override_defaults():
    assert parse_args(["--hold-ms", "450", "--device", "cpu", "--input-device", "2"]) == AppConfig(
        450, "openai/whisper-base", "cpu", 2
    )

@pytest.mark.parametrize("value", ["0", "-1"])
def test_hold_threshold_must_be_positive(value):
    with pytest.raises(SystemExit):
        parse_args(["--hold-ms", value])
```

- [ ] **Step 2: Create a virtual environment, install the package, and verify the tests fail**

Run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest tests\test_config.py -v
```

Expected: collection fails with `ModuleNotFoundError: No module named 'push_to_talk.config'`.

- [ ] **Step 3: Implement the minimal configuration parser and project ignores**

```python
# src/push_to_talk/config.py
from __future__ import annotations
import argparse
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class AppConfig:
    hold_ms: int = 300
    model: str = "openai/whisper-base"
    device: str = "auto"
    input_device: int | None = None

def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed

def parse_args(argv: list[str] | None = None) -> AppConfig:
    parser = argparse.ArgumentParser(description="按住空格进行本地语音转文字")
    parser.add_argument("--hold-ms", type=_positive_int, default=300)
    parser.add_argument("--model", default="openai/whisper-base")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--input-device", type=int)
    args = parser.parse_args(argv)
    return AppConfig(args.hold_ms, args.model, args.device, args.input_device)
```

```python
# src/push_to_talk/__init__.py
__version__ = "0.1.0"
```

```gitignore
.venv/
__pycache__/
.pytest_cache/
*.py[cod]
*.wav
build/
dist/
*.egg-info/
```

- [ ] **Step 4: Run configuration tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_config.py -v`

Expected: 4 tests pass.

- [ ] **Step 5: Commit the independently working configuration**

```powershell
git add pyproject.toml .gitignore src\push_to_talk\__init__.py src\push_to_talk\config.py tests\test_config.py
git commit -m "build: scaffold transcription utility"
```

---

### Task 2: Push-to-Talk State Machine

**Files:**
- Create: `src/push_to_talk/controller.py`
- Create: `tests/test_controller.py`

**Interfaces:**
- Consumes: `Recorder.start()`, `Recorder.stop() -> np.ndarray`, `Transcriber.transcribe(audio) -> str`, `Injector.type_text(text)`, `StatusView.show(state, detail=None)`, and a `submit(callable)` executor function.
- Produces: `ControllerState`, `PushToTalkController.space_down()`, `hold_elapsed()`, `space_up()`, and `close()`.

- [ ] **Step 1: Write state-transition tests with in-memory fakes**

```python
# tests/test_controller.py
import numpy as np
from push_to_talk.controller import ControllerState, PushToTalkController

class Recorder:
    def __init__(self): self.calls = []
    def start(self): self.calls.append("start")
    def stop(self): self.calls.append("stop"); return np.ones(1600, dtype=np.float32)

class Transcriber:
    def transcribe(self, audio): return "你好"

class Injector:
    def __init__(self): self.text = []
    def type_text(self, text): self.text.append(text)

class View:
    def __init__(self): self.states = []
    def show(self, state, detail=None): self.states.append((state, detail))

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
    controller.space_down(); controller.hold_elapsed(); controller.space_up()
    assert recorder.calls == ["start", "stop"]
    assert injector.text == ["你好"]
    assert controller.state is ControllerState.READY

def test_repeated_down_and_busy_input_are_consumed_without_overlap():
    controller, recorder, injector = build()
    assert controller.space_down()
    assert controller.space_down()
    controller.hold_elapsed()
    assert controller.space_down()
    assert recorder.calls == ["start"]
```

- [ ] **Step 2: Run the controller tests and verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_controller.py -v`

Expected: collection fails because `push_to_talk.controller` does not exist.

- [ ] **Step 3: Implement the locked state machine and protocols**

```python
# src/push_to_talk/controller.py
from __future__ import annotations
from enum import Enum, auto
from threading import RLock
from typing import Callable, Protocol
import numpy as np

class ControllerState(Enum):
    READY = auto(); PENDING = auto(); RECORDING = auto(); TRANSCRIBING = auto(); STOPPING = auto()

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
    def __init__(self, recorder, transcriber, injector, view, submit: Callable[[Callable[[], None]], object]):
        self.recorder, self.transcriber, self.injector, self.view = recorder, transcriber, injector, view
        self.submit, self.state, self._lock = submit, ControllerState.READY, RLock()

    def space_down(self) -> bool:
        with self._lock:
            if self.state is ControllerState.READY:
                self.state = ControllerState.PENDING
            return True

    def hold_elapsed(self) -> None:
        with self._lock:
            if self.state is not ControllerState.PENDING: return
            self.recorder.start(); self.state = ControllerState.RECORDING
            self.view.show("录音中")

    def space_up(self) -> bool:
        with self._lock:
            if self.state is ControllerState.PENDING:
                self.state = ControllerState.READY; self.injector.type_text(" "); return True
            if self.state is not ControllerState.RECORDING: return True
            audio = self.recorder.stop(); self.state = ControllerState.TRANSCRIBING
        self.submit(lambda: self._transcribe(audio))
        return True

    def _transcribe(self, audio: np.ndarray) -> None:
        try:
            self.view.show("正在识别")
            text = self.transcriber.transcribe(audio).strip()
            if text: self.injector.type_text(text)
            self.view.show("准备就绪", text or "未识别到文字")
        except Exception as exc:
            self.view.show("错误", str(exc))
        finally:
            with self._lock: self.state = ControllerState.READY

    def close(self) -> None:
        with self._lock:
            self.state = ControllerState.STOPPING
            if hasattr(self.recorder, "close"): self.recorder.close()
```

- [ ] **Step 4: Run controller tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_controller.py -v`

Expected: 3 tests pass.

- [ ] **Step 5: Commit the state machine**

```powershell
git add src\push_to_talk\controller.py tests\test_controller.py
git commit -m "feat: add push-to-talk state machine"
```

---

### Task 3: Microphone Recorder

**Files:**
- Create: `src/push_to_talk/audio.py`
- Create: `tests/test_audio.py`

**Interfaces:**
- Consumes: a SoundDevice-compatible stream factory and optional input-device index.
- Produces: `AudioRecorder.start()`, `stop() -> np.ndarray`, `close()`, and `list_input_devices() -> list[str]`.

- [ ] **Step 1: Write recorder lifecycle and sample-joining tests**

```python
# tests/test_audio.py
import numpy as np
from push_to_talk.audio import AudioRecorder

class Stream:
    def __init__(self, callback, **kwargs): self.callback, self.calls = callback, []
    def start(self): self.calls.append("start")
    def stop(self): self.calls.append("stop")
    def close(self): self.calls.append("close")

def test_recorder_joins_mono_float32_blocks():
    holder = {}
    def factory(**kwargs): holder["stream"] = Stream(**kwargs); return holder["stream"]
    recorder = AudioRecorder(stream_factory=factory)
    recorder.start()
    stream = holder["stream"]
    stream.callback(np.array([[0.1], [0.2]], dtype=np.float32), 2, None, None)
    stream.callback(np.array([[0.3]], dtype=np.float32), 1, None, None)
    result = recorder.stop()
    np.testing.assert_allclose(result, [0.1, 0.2, 0.3])
    assert stream.calls == ["start", "stop", "close"]

def test_stop_without_samples_returns_empty_float32_array():
    recorder = AudioRecorder(stream_factory=lambda **kwargs: Stream(**kwargs))
    recorder.start()
    result = recorder.stop()
    assert result.dtype == np.float32 and result.size == 0
```

- [ ] **Step 2: Run recorder tests and verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_audio.py -v`

Expected: collection fails because `push_to_talk.audio` does not exist.

- [ ] **Step 3: Implement a 16 kHz mono recorder**

```python
# src/push_to_talk/audio.py
from __future__ import annotations
from threading import Lock
from typing import Callable
import numpy as np
import sounddevice as sd

class AudioRecorder:
    def __init__(self, input_device: int | None = None, stream_factory: Callable = sd.InputStream):
        self.input_device, self.stream_factory = input_device, stream_factory
        self._stream, self._blocks, self._lock = None, [], Lock()

    def start(self) -> None:
        with self._lock: self._blocks = []
        self._stream = self.stream_factory(
            samplerate=16000, channels=1, dtype="float32", device=self.input_device, callback=self._callback
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        with self._lock: self._blocks.append(indata[:, 0].copy())

    def stop(self) -> np.ndarray:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop(); stream.close()
        with self._lock:
            return np.concatenate(self._blocks).astype(np.float32, copy=False) if self._blocks else np.empty(0, np.float32)

    def close(self) -> None:
        if self._stream is not None: self.stop()

def list_input_devices() -> list[str]:
    return [f"{i}: {d['name']}" for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
```

- [ ] **Step 4: Run recorder tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_audio.py -v`

Expected: 2 tests pass.

- [ ] **Step 5: Commit the recorder**

```powershell
git add src\push_to_talk\audio.py tests\test_audio.py
git commit -m "feat: record whisper-ready microphone audio"
```

---

### Task 4: Offline Whisper Transcriber

**Files:**
- Create: `src/push_to_talk/transcriber.py`
- Create: `tests/test_transcriber.py`

**Interfaces:**
- Consumes: model ID/path, device option, 16 kHz mono `np.ndarray`, and injectable Transformers factories.
- Produces: `WhisperTranscriber.load()`, `transcribe(audio: np.ndarray) -> str`, and `selected_device`.

- [ ] **Step 1: Write local-only loading and Chinese transcription tests**

```python
# tests/test_transcriber.py
import numpy as np
from push_to_talk.transcriber import WhisperTranscriber

class Batch(dict):
    def to(self, device): self["moved_to"] = device; return self

class Processor:
    def __call__(self, audio, **kwargs): self.call = kwargs; return Batch(input_features="features")
    def batch_decode(self, ids, skip_special_tokens): return [" 你好。 "]

class Model:
    def to(self, device): self.device = device; return self
    def generate(self, **kwargs): self.generated = kwargs; return [[1, 2]]

def test_load_is_local_only_and_transcription_is_chinese():
    calls, processor, model = [], Processor(), Model()
    def processor_factory(name, **kwargs): calls.append(("processor", name, kwargs)); return processor
    def model_factory(name, **kwargs): calls.append(("model", name, kwargs)); return model
    transcriber = WhisperTranscriber("openai/whisper-base", "cpu", processor_factory, model_factory)
    transcriber.load()
    assert all(call[2]["local_files_only"] is True for call in calls)
    assert transcriber.transcribe(np.ones(16000, np.float32)) == "你好。"
    assert processor.call == {"sampling_rate": 16000, "return_tensors": "pt"}
    assert model.generated["language"] == "zh" and model.generated["task"] == "transcribe"

def test_empty_or_too_short_audio_skips_model():
    transcriber = WhisperTranscriber("model", "cpu", lambda *a, **k: None, lambda *a, **k: None)
    assert transcriber.transcribe(np.empty(0, np.float32)) == ""
```

- [ ] **Step 2: Run transcriber tests and verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_transcriber.py -v`

Expected: collection fails because `push_to_talk.transcriber` does not exist.

- [ ] **Step 3: Implement local cached loading with CUDA fallback**

```python
# src/push_to_talk/transcriber.py
from __future__ import annotations
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

class WhisperTranscriber:
    def __init__(self, model_name: str, device: str = "auto", processor_factory=AutoProcessor.from_pretrained,
                 model_factory=AutoModelForSpeechSeq2Seq.from_pretrained):
        self.model_name, self.requested_device = model_name, device
        self.processor_factory, self.model_factory = processor_factory, model_factory
        self.processor = self.model = None
        self.selected_device = "cpu"

    def load(self) -> None:
        wants_cuda = self.requested_device in ("auto", "cuda")
        self.selected_device = "cuda" if wants_cuda and torch.cuda.is_available() else "cpu"
        if self.requested_device == "cuda" and self.selected_device != "cuda":
            raise RuntimeError("已指定 CUDA，但 PyTorch 未检测到可用 CUDA")
        self.processor = self.processor_factory(self.model_name, local_files_only=True)
        dtype = torch.float16 if self.selected_device == "cuda" else torch.float32
        self.model = self.model_factory(self.model_name, local_files_only=True, torch_dtype=dtype).to(self.selected_device)

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < 800: return ""
        if self.processor is None or self.model is None: raise RuntimeError("转写模型尚未加载")
        batch = self.processor(audio, sampling_rate=16000, return_tensors="pt").to(self.selected_device)
        with torch.inference_mode():
            ids = self.model.generate(**batch, language="zh", task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
```

- [ ] **Step 4: Run transcriber tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_transcriber.py -v`

Expected: 2 tests pass without loading the real model.

- [ ] **Step 5: Commit the transcriber**

```powershell
git add src\push_to_talk\transcriber.py tests\test_transcriber.py
git commit -m "feat: transcribe from offline whisper cache"
```

---

### Task 5: Windows Keyboard Hook and Unicode Injection

**Files:**
- Create: `src/push_to_talk/windows_input.py`
- Create: `tests/test_windows_input.py`

**Interfaces:**
- Consumes: `on_down() -> bool`, `on_up() -> bool`, `on_hold()`, and hold threshold milliseconds.
- Produces: `WindowsTextInjector.type_text(text)`, `WindowsKeyboardHook.install()`, `uninstall()`, and `run_message_loop()`.

- [ ] **Step 1: Write pure event-construction and hold-timer tests**

```python
# tests/test_windows_input.py
from push_to_talk.windows_input import INJECTED_MARKER, build_unicode_events, HoldGate

def test_unicode_events_have_down_up_pairs_and_internal_marker():
    events = build_unicode_events("你 A")
    assert len(events) == 6
    assert [event.scan for event in events[::2]] == [ord("你"), ord(" "), ord("A")]
    assert all(event.extra_info == INJECTED_MARKER for event in events)
    assert [event.key_up for event in events] == [False, True] * 3

def test_hold_gate_fires_only_if_key_remains_down():
    callbacks = []
    gate = HoldGate(300, lambda: callbacks.append("hold"))
    gate.key_down(); gate.fire_for_test(); assert callbacks == ["hold"]
    gate.key_up(); gate.fire_for_test(); assert callbacks == ["hold"]
```

- [ ] **Step 2: Run Windows input tests and verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_windows_input.py -v`

Expected: collection fails because `push_to_talk.windows_input` does not exist.

- [ ] **Step 3: Implement testable Unicode events, timer gate, and Windows adapters**

Implement these exact public data types first, then translate them to `INPUT` structures inside the injector:

```python
# src/push_to_talk/windows_input.py (public/testable core)
from dataclasses import dataclass
from threading import Lock, Timer
from typing import Callable

INJECTED_MARKER = 0x50545401

@dataclass(frozen=True, slots=True)
class UnicodeEvent:
    scan: int
    key_up: bool
    extra_info: int = INJECTED_MARKER

def build_unicode_events(text: str) -> list[UnicodeEvent]:
    events = []
    encoded = text.encode("utf-16-le")
    units = [int.from_bytes(encoded[i:i+2], "little") for i in range(0, len(encoded), 2)]
    for unit in units:
        events.extend((UnicodeEvent(unit, False), UnicodeEvent(unit, True)))
    return events

class HoldGate:
    def __init__(self, hold_ms: int, on_hold: Callable[[], None]):
        self.seconds, self.on_hold = hold_ms / 1000, on_hold
        self._down, self._timer, self._lock = False, None, Lock()
    def key_down(self):
        with self._lock:
            if self._down: return
            self._down = True; self._timer = Timer(self.seconds, self._fire); self._timer.start()
    def _fire(self):
        with self._lock: active = self._down
        if active: self.on_hold()
    def fire_for_test(self): self._fire()
    def key_up(self):
        with self._lock:
            self._down = False
            if self._timer: self._timer.cancel()
```

Complete `WindowsTextInjector` using `ctypes.WinDLL("user32", use_last_error=True).SendInput`, `KEYEVENTF_UNICODE = 0x0004`, and `KEYEVENTF_KEYUP = 0x0002`. Raise `OSError(ctypes.get_last_error(), "SendInput 失败")` when the inserted count differs from the event count.

Complete `WindowsKeyboardHook` using `WH_KEYBOARD_LL = 13`, `VK_SPACE = 0x20`, `WM_KEYDOWN/WM_SYSKEYDOWN`, and `WM_KEYUP/WM_SYSKEYUP`. Requirements:

- Pass through events whose `dwExtraInfo == INJECTED_MARKER`.
- Return `1` only for physical space down/up messages; call `CallNextHookEx` for every other event.
- On first down, call `controller.space_down()` and `HoldGate.key_down()`.
- On up, call `HoldGate.key_up()` then `controller.space_up()`.
- Keep the callback object alive for the installed hook lifetime.
- `uninstall()` must be idempotent.
- `run_message_loop()` calls `GetMessageW`, `TranslateMessage`, and `DispatchMessageW` until `WM_QUIT`.

- [ ] **Step 4: Run Windows input tests and the complete unit suite**

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Expected: all tests pass; no real global hook is installed by tests.

- [ ] **Step 5: Commit Windows input support**

```powershell
git add src\push_to_talk\windows_input.py tests\test_windows_input.py
git commit -m "feat: add Windows space hook and Unicode input"
```

---

### Task 6: Composition Root, Status, Error Recovery, and Documentation

**Files:**
- Create: `src/push_to_talk/status.py`
- Create: `src/push_to_talk/main.py`
- Modify: `src/push_to_talk/controller.py`
- Modify: `tests/test_controller.py`
- Create: `tests/test_main.py`
- Create: `README.md`

**Interfaces:**
- Consumes: all adapters from Tasks 1–5.
- Produces: `ConsoleStatusView.show()`, `build_app(config) -> RunningApp`, `RunningApp.run()`, `close()`, and console entry point `main(argv=None) -> int`.

- [ ] **Step 1: Add failing recovery and composition tests**

```python
# append to tests/test_controller.py
def test_transcription_error_returns_to_ready_and_reports_error():
    controller, recorder, injector = build()
    controller.transcriber.transcribe = lambda audio: (_ for _ in ()).throw(RuntimeError("推理失败"))
    controller.space_down(); controller.hold_elapsed(); controller.space_up()
    assert controller.state is ControllerState.READY
    assert controller.view.states[-1] == ("错误", "推理失败")
```

```python
# tests/test_main.py
from push_to_talk.config import AppConfig
from push_to_talk.main import main

def test_main_closes_app_after_keyboard_interrupt():
    calls = []
    class App:
        def run(self): calls.append("run"); raise KeyboardInterrupt
        def close(self): calls.append("close")
    result = main([], app_factory=lambda config: App())
    assert result == 0
    assert calls == ["run", "close"]

def test_startup_error_is_printed_and_returns_nonzero(capsys):
    def fail(config): raise FileNotFoundError("本地模型不存在")
    assert main([], app_factory=fail) == 1
    assert "本地模型不存在" in capsys.readouterr().err
```

- [ ] **Step 2: Run new tests and verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_controller.py tests\test_main.py -v`

Expected: main tests fail because `push_to_talk.main` does not exist; recovery assertion may expose missing public fake attributes and should be fixed in the test fixture without changing production behavior.

- [ ] **Step 3: Implement console status and application lifecycle**

```python
# src/push_to_talk/status.py
from datetime import datetime

class ConsoleStatusView:
    def show(self, state: str, detail: str | None = None) -> None:
        suffix = f"：{detail}" if detail else ""
        print(f"[{datetime.now():%H:%M:%S}] {state}{suffix}", flush=True)
```

Implement `RunningApp` and `build_app` in `main.py` with this exact ownership order:

1. Create `ConsoleStatusView` and show `正在加载模型`.
2. Create `AudioRecorder(config.input_device)`; validate the selected/default input device with `sounddevice.check_input_settings(device=..., channels=1, samplerate=16000)` and include `list_input_devices()` in any error.
3. Create and load `WhisperTranscriber(config.model, config.device)`.
4. If `config.device == "auto"` and `selected_device == "cpu"`, show a CPU fallback warning.
5. Create one `ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcriber")`.
6. Create the controller, injector, hold gate, and keyboard hook.
7. `RunningApp.run()` installs the hook, shows `准备就绪`, and enters the Windows message loop.
8. `RunningApp.close()` sets controller stopping state, uninstalls the hook, closes the recorder, shuts down the executor with `wait=True, cancel_futures=True`, and is idempotent.
9. Register a Windows console control handler that posts `WM_QUIT`; remove it during close.

Implement the entry point using the tested dependency seam:

```python
def main(argv=None, app_factory=build_app) -> int:
    app = None
    try:
        app = app_factory(parse_args(argv))
        app.run()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 1
    finally:
        if app is not None: app.close()
```

Ensure `controller.hold_elapsed()` catches recorder-start exceptions, reports them, and returns to `READY`; ensure `space_up()` catches recorder-stop exceptions with the same recovery. These paths must have explicit tests using recorders that raise from `start()` and `stop()`.

- [ ] **Step 4: Write operator documentation**

Create `README.md` containing these concrete sections:

- Explanation that Qwen3-TTS is TTS and cached Whisper Base performs ASR.
- Python 3.14 virtual-environment installation commands.
- Exact launch command: `.\.venv\Scripts\push-to-talk.exe`.
- Options and defaults for `--hold-ms`, `--model`, `--device`, and `--input-device`.
- Usage: quick tap inserts space; hold at least 300 ms, speak, release, wait without changing focus.
- Troubleshooting for missing cache, microphone selection, CUDA fallback, administrator/elevated target apps, and visible recognition output after injection failure.
- Manual acceptance checklist covering Notepad, clipboard preservation, repeated transcription, busy-state behavior, and Ctrl+C cleanup.
- Statement that no audio files are saved and no recognition request is sent online.

- [ ] **Step 5: Run automated verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\push-to-talk.exe --help
```

Expected: all tests pass, `pip check` reports no broken requirements, and help lists all four options.

- [ ] **Step 6: Run real-model smoke verification**

Run:

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -c "from push_to_talk.transcriber import WhisperTranscriber; t=WhisperTranscriber('openai/whisper-base','auto'); t.load(); print(t.selected_device)"
Remove-Item Env:HF_HUB_OFFLINE
```

Expected: prints `cuda` when the installed PyTorch build exposes CUDA, otherwise prints `cpu`; it succeeds with networking disabled and does not download files.

- [ ] **Step 7: Perform manual Windows acceptance**

Run `.\.venv\Scripts\push-to-talk.exe`, open Notepad, and verify in order:

1. A quick space tap inserts exactly one space.
2. Holding space for at least 300 ms shows `录音中`; speaking Chinese and releasing injects the recognized text.
3. The clipboard content is unchanged.
4. Several consecutive recordings inject in result order.
5. Space presses during `正在识别` do not start a second recording or leave the space key broken.
6. Ctrl+C exits; afterward the space key and microphone work normally.

- [ ] **Step 8: Commit the complete command-line application**

```powershell
git add src\push_to_talk\status.py src\push_to_talk\main.py src\push_to_talk\controller.py tests\test_controller.py tests\test_main.py README.md
git commit -m "feat: deliver offline push-to-talk CLI"
```

---

### Task 7: Final Verification and Release Snapshot

**Files:**
- Modify only files required by failures found in this task.

**Interfaces:**
- Consumes: the complete console application.
- Produces: a verified working tree and release-ready commit history.

- [ ] **Step 1: Run the full clean verification suite**

Run:

```powershell
git status --short
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\push-to-talk.exe --help
```

Expected: working tree is clean, all tests pass, dependencies are consistent, and CLI help succeeds.

- [ ] **Step 2: Inspect the committed diff and requirements coverage**

Run:

```powershell
git log --oneline --decorate -8
git diff HEAD~6..HEAD --check
git grep -n -E "TODO|TBD|pass$" -- ':!docs/superpowers/plans/*'
```

Expected: no whitespace errors and no unfinished production placeholders. A `pass` used only in a protocol method body is acceptable after manual inspection.

- [ ] **Step 3: Record fixes only if verification exposed a defect**

For each defect, first add a focused failing regression test, run that single test to observe failure, implement the smallest fix, rerun the single test and full suite, then commit:

```powershell
git add src tests README.md pyproject.toml
git commit -m "fix: resolve final verification defect"
```

If no defect is found, do not create an empty commit.
