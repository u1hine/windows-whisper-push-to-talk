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
