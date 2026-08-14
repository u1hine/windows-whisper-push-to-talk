# Task 3 report: Microphone Recorder

Status: complete

Summary: Added a thread-safe 16 kHz mono float32 `AudioRecorder` with start/stop/close lifecycle, callback sample copying and joining, stream cleanup, and input-device listing. Added lifecycle and empty-recording tests.

Commit: `e9a806b` (`feat: record whisper-ready microphone audio`)

## TDD results

- RED: `\.venv\Scripts\python.exe -m pytest tests\test_audio.py -v` — collection failed as expected with `ModuleNotFoundError: No module named 'push_to_talk.audio'`.
- GREEN: `\.venv\Scripts\python.exe -m pytest tests\test_audio.py -v` — 2 passed.
- Regression: `\.venv\Scripts\python.exe -m pytest -v` — 13 passed.

## Self-review

- Callback data is copied while under a lock, so SoundDevice-owned buffers cannot be reused underneath the recorder.
- Stream ownership is taken atomically; stop always closes the stream even if stopping raises, and lifecycle operations are serialized for backend-thread calls.
- No unrelated files were changed.

## Round 1 review fixes

- Duplicate `start()` is now rejected with `RuntimeError("recorder is already running")`; the active stream remains owned and old callbacks cannot enter a replacement session.
- Added coverage for duplicate-start rejection, startup failure cleanup/retry, and a callback completing concurrently with `stop()`.
- Related: `\.venv\Scripts\python.exe -m pytest tests\test_audio.py -v` — 5 passed.
- Full: `\.venv\Scripts\python.exe -m pytest -v` — 16 passed.
