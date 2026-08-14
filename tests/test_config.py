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
