import re
from threading import get_native_id

import pytest

import push_to_talk.main as main_module
from push_to_talk.config import AppConfig
from push_to_talk.main import RunningApp, WindowsConsoleQuitHandler, build_app, main
from push_to_talk.status import ConsoleStatusView


def test_main_closes_app_after_keyboard_interrupt():
    calls = []

    class App:
        def run(self):
            calls.append("run")
            raise KeyboardInterrupt

        def close(self):
            calls.append("close")

    result = main([], app_factory=lambda _config: App())

    assert result == 0
    assert calls == ["run", "close"]


def test_startup_error_is_printed_and_returns_nonzero(capsys):
    def fail(_config):
        raise FileNotFoundError("本地模型不存在")

    assert main([], app_factory=fail) == 1
    assert "本地模型不存在" in capsys.readouterr().err


@pytest.mark.parametrize("failure_stage", ["startup", "run"])
def test_main_labels_failure_stage_and_preserves_explicit_cause_chain(
    failure_stage, capsys
):
    """Fails if a hook/construction wrapper hides its actionable inner exception."""
    def raise_wrapped():
        try:
            raise OSError("inner device failure")
        except OSError as cause:
            raise RuntimeError("outer lifecycle failure") from cause

    class App:
        def run(self):
            raise_wrapped()

        def close(self):
            pass

    factory = (
        (lambda _config: raise_wrapped())
        if failure_stage == "startup"
        else (lambda _config: App())
    )

    assert main([], app_factory=factory) == 1
    output = capsys.readouterr().err
    expected_label = "启动失败" if failure_stage == "startup" else "运行失败"
    assert expected_label in output
    assert "outer lifecycle failure" in output
    assert "inner device failure" in output


@pytest.mark.parametrize(
    ("run_error", "expected_code", "expected_run_message"),
    [
        (KeyboardInterrupt(), 1, None),
        (RuntimeError("消息循环失败"), 1, "消息循环失败"),
    ],
)
def test_main_cleanup_failure_returns_nonzero_and_preserves_run_error(
    run_error, expected_code, expected_run_message, capsys
):
    class App:
        def run(self):
            raise run_error

        def close(self):
            raise RuntimeError("钩子清理失败")

    assert main([], app_factory=lambda _config: App()) == expected_code
    error_output = capsys.readouterr().err
    assert "清理失败：钩子清理失败" in error_output
    if expected_run_message is not None:
        assert expected_run_message in error_output


def test_main_returns_nonzero_when_normal_run_has_cleanup_failure(capsys):
    class App:
        def run(self):
            pass

        def close(self):
            raise RuntimeError("钩子清理失败")

    assert main([], app_factory=lambda _config: App()) == 1
    assert "清理失败：钩子清理失败" in capsys.readouterr().err


def test_main_reports_individual_errors_from_cleanup_group(capsys):
    class App:
        def run(self):
            raise KeyboardInterrupt

        def close(self):
            raise ExceptionGroup(
                "应用清理失败",
                [OSError("UnhookWindowsHookEx failed"), RuntimeError("stream failed")],
            )

    assert main([], app_factory=lambda _config: App()) == 1
    error_output = capsys.readouterr().err
    assert "UnhookWindowsHookEx failed" in error_output
    assert "stream failed" in error_output


def test_console_status_view_prints_timestamp_state_and_detail(capsys):
    ConsoleStatusView().show("错误", "麦克风不可用")

    output = capsys.readouterr().out
    assert re.fullmatch(r"\[\d{2}:\d{2}:\d{2}\] 错误：麦克风不可用\n", output)


def test_build_app_validates_microphone_loads_offline_model_and_uses_one_worker(
    monkeypatch,
):
    events = []

    class View:
        def show(self, state, detail=None):
            events.append(("view", state, detail))

    class Recorder:
        def __init__(self, input_device):
            events.append(("recorder", input_device))

        def close(self):
            events.append(("recorder.close",))

    class Transcriber:
        def __init__(self, model, device):
            events.append(("transcriber", model, device))
            self.selected_device = "cpu"
            self.fallback_reason = "CUDA driver mismatch"

        def load(self):
            events.append(("transcriber.load",))

    class Executor:
        def __init__(self, *, max_workers, thread_name_prefix):
            events.append(("executor", max_workers, thread_name_prefix))

        def submit(self, function):
            return function()

        def shutdown(self, *, wait, cancel_futures):
            events.append(("executor.shutdown", wait, cancel_futures))

    class Injector:
        def __init__(self):
            events.append(("injector",))

    class Foreground:
        def __init__(self):
            events.append(("foreground",))

    class Controller:
        def __init__(
            self, recorder, transcriber, injector, view, submit, *, foreground
        ):
            events.append(
                ("controller", recorder, transcriber, injector, view, foreground)
            )
            self.submit = submit

    class Hook:
        def __init__(self, controller, hold_ms):
            events.append(("hook", controller, hold_ms))

    class ConsoleHandler:
        def __init__(self):
            events.append(("console_handler",))

    monkeypatch.setattr(main_module, "ConsoleStatusView", View)
    monkeypatch.setattr(main_module, "AudioRecorder", Recorder)
    monkeypatch.setattr(main_module, "WhisperTranscriber", Transcriber)
    monkeypatch.setattr(main_module, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(main_module, "WindowsTextInjector", Injector)
    monkeypatch.setattr(main_module, "WindowsForegroundWindow", Foreground)
    monkeypatch.setattr(main_module, "PushToTalkController", Controller)
    monkeypatch.setattr(main_module, "WindowsKeyboardHook", Hook)
    monkeypatch.setattr(main_module, "WindowsConsoleQuitHandler", ConsoleHandler)
    monkeypatch.setattr(
        main_module.sd,
        "check_input_settings",
        lambda **settings: events.append(("check_input", settings)),
    )

    app = build_app(
        AppConfig(
            hold_ms=450,
            model="C:\\models\\whisper-base",
            device="auto",
            input_device=7,
        )
    )

    assert isinstance(app, RunningApp)
    assert events[0] == ("view", "正在加载模型", None)
    assert ("check_input", {"device": 7, "channels": 1, "samplerate": 16000}) in events
    assert events.index(("transcriber.load",)) < events.index(
        ("view", "CUDA 加载失败，已回退 CPU", "CUDA driver mismatch")
    )
    assert ("executor", 1, "transcriber") in events
    assert ("foreground",) in events
    hook_event = next(event for event in events if event[0] == "hook")
    assert hook_event[2] == 450


def test_build_app_reports_available_input_devices_when_validation_fails(
    monkeypatch,
):
    class Recorder:
        def __init__(self, _input_device):
            pass

        def close(self):
            pass

    monkeypatch.setattr(main_module, "AudioRecorder", Recorder)
    monkeypatch.setattr(main_module, "ConsoleStatusView", lambda: type(
        "View", (), {"show": lambda self, state, detail=None: None}
    )())
    monkeypatch.setattr(
        main_module.sd,
        "check_input_settings",
        lambda **_settings: (_ for _ in ()).throw(RuntimeError("invalid device")),
    )
    monkeypatch.setattr(
        main_module, "list_input_devices", lambda: ["2: USB Microphone", "5: Array"]
    )

    with pytest.raises(RuntimeError) as caught:
        build_app(AppConfig(input_device=99))

    message = str(caught.value)
    assert "invalid device" in message
    assert "2: USB Microphone" in message
    assert "5: Array" in message


def test_build_app_cleans_all_resources_without_overriding_construction_error(
    monkeypatch,
):
    cleanup_calls = []

    class View:
        def show(self, _state, _detail=None):
            pass

    class Recorder:
        def __init__(self, _input_device):
            pass

        def close(self):
            cleanup_calls.append("recorder.close")
            raise OSError("录音器清理失败")

    class Transcriber:
        selected_device = "cpu"

        def __init__(self, _model, _device):
            pass

        def load(self):
            pass

    class Executor:
        def __init__(self, *, max_workers, thread_name_prefix):
            assert (max_workers, thread_name_prefix) == (1, "transcriber")

        def shutdown(self, *, wait, cancel_futures):
            cleanup_calls.append("executor.shutdown")
            assert (wait, cancel_futures) == (True, True)
            raise RuntimeError("executor 清理失败")

    class FailingInjector:
        def __init__(self):
            raise RuntimeError("注入器构造失败")

    monkeypatch.setattr(main_module, "ConsoleStatusView", View)
    monkeypatch.setattr(main_module, "AudioRecorder", Recorder)
    monkeypatch.setattr(main_module, "WhisperTranscriber", Transcriber)
    monkeypatch.setattr(main_module, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(main_module, "WindowsTextInjector", FailingInjector)
    monkeypatch.setattr(main_module.sd, "check_input_settings", lambda **_kwargs: None)

    with pytest.raises(RuntimeError, match="注入器构造失败") as caught:
        build_app(AppConfig(device="cpu"))

    assert cleanup_calls == ["recorder.close", "executor.shutdown"]
    assert isinstance(caught.value.__cause__, BaseExceptionGroup)
    assert [str(error) for error in caught.value.__cause__.exceptions] == [
        "录音器清理失败",
        "executor 清理失败",
    ]


def test_running_app_runs_and_closes_owned_resources_once_on_installing_thread():
    events = []
    install_thread = []

    class Controller:
        def begin_stopping(self):
            events.append("controller.stop")

    class Hook:
        def install(self):
            install_thread.append(get_native_id())
            events.append("hook.install")

        def run_message_loop(self):
            events.append("hook.loop")

        def uninstall(self):
            assert get_native_id() == install_thread[0]
            events.append("hook.uninstall")

    class Recorder:
        def close(self):
            events.append("recorder.close")

    class Executor:
        def shutdown(self, *, wait, cancel_futures):
            events.append(("executor.shutdown", wait, cancel_futures))

    class View:
        def show(self, state, detail=None):
            events.append(("view", state, detail))

    class ConsoleHandler:
        def install(self, thread_id):
            assert thread_id == get_native_id()
            events.append("console.install")

        def uninstall(self):
            events.append("console.uninstall")

    app = RunningApp(
        controller=Controller(),
        hook=Hook(),
        recorder=Recorder(),
        executor=Executor(),
        view=View(),
        console_handler=ConsoleHandler(),
    )

    app.run()
    app.close()
    app.close()

    assert events == [
        "hook.install",
        "console.install",
        ("view", "准备就绪", None),
        "hook.loop",
        "controller.stop",
        "hook.uninstall",
        "recorder.close",
        ("executor.shutdown", True, True),
        "console.uninstall",
    ]


def test_console_handler_posts_quit_without_running_cleanup_on_callback_thread():
    calls = []

    class Function:
        def __init__(self, implementation):
            self.implementation = implementation
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)
            return self.implementation(*args)

    class Kernel32:
        def __init__(self):
            self.SetConsoleCtrlHandler = Function(lambda _callback, _add: 1)

    class User32:
        def __init__(self):
            self.PostThreadMessageW = Function(
                lambda thread_id, message, w_param, l_param: (
                    calls.append((thread_id, message, w_param, l_param)),
                    1,
                )[1]
            )

    kernel32, user32 = Kernel32(), User32()
    handler = WindowsConsoleQuitHandler(kernel32=kernel32, user32=user32)
    handler.install(4242)

    assert handler.callback(0) == 1
    assert calls == [(4242, 0x0012, 0, 0)]

    handler.uninstall()
    assert [call[1] for call in kernel32.SetConsoleCtrlHandler.calls] == [1, 0]


def _make_lifecycle_app(events):
    class Controller:
        def begin_stopping(self):
            events.append("controller.stop")

    class Hook:
        def install(self):
            events.append("hook.install")

        def run_message_loop(self):
            events.append("hook.loop")

        def uninstall(self):
            events.append("hook.uninstall")

    class Recorder:
        def close(self):
            events.append("recorder.close")

    class Executor:
        def shutdown(self, *, wait, cancel_futures):
            events.append(("executor.shutdown", wait, cancel_futures))

    class View:
        def show(self, state, detail=None):
            events.append(("view", state, detail))

    class ConsoleHandler:
        def install(self, _thread_id):
            events.append("console.install")

        def uninstall(self):
            events.append("console.uninstall")

    return RunningApp(
        controller=Controller(),
        hook=Hook(),
        recorder=Recorder(),
        executor=Executor(),
        view=View(),
        console_handler=ConsoleHandler(),
    )


def test_running_app_rejects_a_second_run():
    events = []
    app = _make_lifecycle_app(events)

    app.run()

    with pytest.raises(RuntimeError, match="already been run"):
        app.run()
    assert events.count("hook.install") == 1


def test_running_app_rejects_run_after_close():
    events = []
    app = _make_lifecycle_app(events)
    app.close()

    with pytest.raises(RuntimeError, match="closed"):
        app.run()
    assert "hook.install" not in events
