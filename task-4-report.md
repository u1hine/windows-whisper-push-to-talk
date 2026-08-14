# Task 4 report: Offline Whisper Transcriber

Status: complete

Commit: `ddcafc0` (`feat: transcribe from offline whisper cache`)

## Delivered

- Added `WhisperTranscriber.load()` using injected Transformers factories with `local_files_only=True` for both processor and model.
- Selects CUDA only when requested/automatic and available; explicit unavailable CUDA raises a clear error. CPU uses `float32`, CUDA uses `float16`.
- Added Chinese transcription at the 16 kHz processor boundary with `language="zh"`, `task="transcribe"`, inference mode, whitespace trimming, and short-audio suppression.

## TDD and verification

- RED: `\.venv\Scripts\python.exe -m pytest tests\test_transcriber.py -v` failed at collection with `ModuleNotFoundError: No module named 'push_to_talk.transcriber'`.
- GREEN: the same command passed: 3 tests, with factories injected so no real model is loaded.
- Regression: `\.venv\Scripts\python.exe -m pytest -v` passed: 19 tests.
- Self-review: model/processor loading is local-cache-only, the processor always receives a 16,000 Hz rate, and runtime inference cannot occur before successful loading except for deliberately skipped short audio.

## API note

The specified `AutoProcessor` and `AutoModelForSpeechSeq2Seq` imports work in the installed Transformers 5.15 environment. No API deviation was needed.
