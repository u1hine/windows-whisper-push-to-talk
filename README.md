# 按住空格语音转文字

这是一个 Windows 命令行工具：轻点空格会输入普通空格，按住空格说话后松开，则会在当前光标位置输入识别文字。

Qwen3-TTS 是文本转语音（TTS）模型，不负责语音识别。本项目的语音转文字（ASR）使用已缓存在本机的 Whisper Base，默认模型 ID 为 `openai/whisper-base`。

## 环境与安装

需要 Windows 64 位和 Python 3.14（项目支持 `>=3.14,<3.15`）。在项目根目录打开 PowerShell：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

启动前，确保 Whisper Base 已在当前 Windows 用户的 Hugging Face 缓存中，或准备好完整的本地模型快照目录。程序以 `local_files_only=True` 加载模型，不会在启动时下载缺失文件。

## 启动

使用默认配置：

```powershell
.\.venv\Scripts\push-to-talk.exe
```

可用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--hold-ms` | `300` | 判定长按的毫秒数，必须大于 0 |
| `--model` | `openai/whisper-base` | Hugging Face 缓存中的模型 ID，或本地快照路径 |
| `--device` | `auto` | `auto`、`cuda` 或 `cpu`；`auto` 优先 CUDA，不可用时回退 CPU |
| `--input-device` | 系统默认输入设备 | SoundDevice 输入设备编号 |

例如，使用输入设备 2、450 ms 长按阈值和本地模型快照：

```powershell
.\.venv\Scripts\push-to-talk.exe --input-device 2 --hold-ms 450 --model C:\models\whisper-base --device auto
```

## 使用方法

1. 启动后等待控制台显示“准备就绪”。
2. 轻点并在 300 ms 内松开空格，会在当前光标处输入一个空格。
3. 按住空格至少 300 ms，看到“录音中”后说话。
4. 松开空格后等待识别；在文字输入前不要切换窗口或改变焦点。
5. 按 `Ctrl+C` 退出，程序会先停止接受新任务，再解除键盘钩子并释放麦克风和转写工作线程。

“正在识别”期间的新空格按键会被消耗，不会启动第二段录音，也不会额外输入空格。

## 故障排查

### 本地模型不存在或缓存不完整

应用不会联网补全模型。请在可联网环境中通过你信任的方式准备完整的 `openai/whisper-base` 缓存，再将缓存复制到运行用户；也可以把完整快照目录传给 `--model`。错误中指向哪个文件，就补齐该快照后重试。

### 麦克风不可用或选错设备

启动失败时会列出可用输入设备。也可手动查看编号：

```powershell
.\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

用 `--input-device <编号>` 重新启动。同时检查 Windows “设置 > 隐私和安全性 > 麦克风”中的权限，以及设备是否被其他程序独占。

### CUDA 不可用或回退 CPU

`--device auto` 在 CUDA 不可用时会显示“CPU 模式可能较慢”，程序仍可工作。查看 PyTorch 是否看到 CUDA：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

若显式指定 `--device cuda` 却报错，请检查 NVIDIA 驱动与已安装 PyTorch 版本的 CUDA 支持；需要立即使用时可改为 `--device cpu`。

### 无法向管理员应用输入文字

Windows 会阻止低权限进程向更高权限进程注入键盘输入。若目标程序以管理员身份运行，请从同样以管理员身份打开的 PowerShell 启动本工具；不需要管理员权限时，优先让两个程序都以普通用户运行。

### 识别成功但文字没有注入

查看控制台最后一条“错误”。文字注入失败时，错误详情会保留完整的“识别结果”，可手动复制该文本，然后检查目标窗口焦点和权限级别。

## 人工验收清单

在记事本中按顺序检查：

- [ ] 轻点空格只输入一个空格。
- [ ] 长按空格说中文，松开后识别文字出现在记事本。
- [ ] 验收前设置一段剪贴板内容，识别后确认剪贴板内容未改变。
- [ ] 连续完成多次录音，结果顺序与说话顺序一致。
- [ ] 在“正在识别”时按空格，不会启动重叠录音，也不会留下意外空格。
- [ ] 按 `Ctrl+C` 退出后，空格键与麦克风可立即被其他程序正常使用。

## 隐私与离线边界

录音数据只保存在进程内存中，本工具不会保存音频文件。模型仅从本地缓存或本地路径加载，语音识别在本机执行，不会向网络服务发送录音或识别请求。
