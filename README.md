# ASR-TTS Service

基于 FunASR 的语音识别与 CosyVoice2 语音合成服务。ASR 可通过 Docker Compose 部署，ASR 和 TTS 可在已配置推理依赖的 Python 环境中运行。

## 功能特性

### ASR 语音识别
- **模型**: Paraformer-large-vad-punc (220M 参数)
- **VAD**: FSMN VAD
- **标点**: CT-Transformer

### TTS 语音合成
- **模型**: CosyVoice2-0.5B
- **说话人**: 通过参考音频和对应文本注册。接口返回当前可用音色。

## 快速开始

### 1. 准备模型

将 ModelScope 模型下载到项目根目录的 `models/<模型名>`，其中模型名是下列 ID 中斜杠后的部分。

| 用途 | ModelScope ID |
|------|---------------|
| 识别 | `iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch` |
| 语音活动检测 | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |
| 标点 | `iic/punc_ct-transformer_cn-en-common-vocab471067-large` |
| 说话人分段 | `iic/speech_campplus_sv_zh-cn_16k-common` |
| 语音合成 | `iic/CosyVoice2-0.5B` |

有 uv 时可用以下命令下载 VAD 模型。下载其他模型时替换模型 ID 和目标目录。CAM++ 模型只在开启说话人分离时需要，CosyVoice2 模型用于 TTS。

```bash
uvx --python 3.10 --from modelscope==1.40.3 modelscope download iic/speech_fsmn_vad_zh-cn-16k-common-pytorch --local-dir models/speech_fsmn_vad_zh-cn-16k-common-pytorch
```

### 2. 启动

有 NVIDIA GPU 容器运行环境时，从项目根目录构建并启动 **ASR 镜像**。容器默认在本机端口 8081 提供服务，等待健康检查通过后即可上传音频。

```bash
docker compose up --build --wait
curl http://127.0.0.1:8081/health
```

有 NVIDIA GPU 的 Linux Docker 主机可以用以下命令验收镜像。脚本使用独立的 Compose 项目和 18081 端口，检查 GPU、模型加载和 WAV 上传，然后关闭测试容器。需要改端口时设置 `ASR_SMOKE_PORT`。

```bash
bash scripts/smoke-docker.sh path/to/speech.wav
```

在装有 Git、uv 和 NVIDIA 驱动的 Windows x64 机器上，从 PowerShell 初始化并启动 ASR 与 TTS。安装脚本会检出本项目固定的 CosyVoice 与 Matcha-TTS 版本，并在项目内准备 Python 3.10、CUDA 12.1 版 PyTorch 和 FFmpeg。

```powershell
.\scripts\setup-tts.ps1
.\scripts\start-local.ps1
```

已有包含 Matcha-TTS 的 CosyVoice 工作副本时，可将它传给 `setup-tts.ps1 -CosyVoicePath <路径>`。

### 3. 测试

```bash
# 健康检查
curl http://localhost:8081/health

# ASR 识别音频文件
curl -X POST http://localhost:8081/api/v1/asr/recognize \
  -F "file=@test.wav"

# TTS 查看可用说话人
curl -X GET http://localhost:8081/api/v1/tts/speakers

# TTS 文本转语音
curl -X POST http://localhost:8081/api/v1/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "你好，欢迎使用语音合成", "speaker": "中文女", "speed": 1.0}'

# TTS 下载音频文件
curl -X POST http://localhost:8081/api/v1/tts/synthesize/audio \
  -H "Content-Type: application/json" \
  -d '{"text": "你好", "speaker": "中文女"}' \
  --output tts_output.wav
```

## API 接口

### ASR 接口

#### POST /api/v1/asr/recognize
上传音频文件进行识别

**请求**: `multipart/form-data`
- `file`: 音频文件

**支持格式**: WAV、MP3、PCM、M4A、FLAC、OGG、AAC、WebM。裸 PCM 按 16 kHz、单声道、有符号 16 位小端解析。上传默认最多 25 MiB，音频默认最长 300 秒。分句时间戳以毫秒计。

普通转写默认启用分句和时间戳。将 `ASR_ENABLE_DIARIZATION` 设为 `1` 后重启服务，可在分句结果中获得录音内的说话人编号 `spk`。编号由模型逐条录音估计，同一个人在短片段拼接的录音中可能被分配到不同编号。

开启说话人分离后，如已知录音有两名说话人，可在上传接口或路径识别接口的查询参数中传入 `speaker_count=2`。允许值为 1–15。省略时由模型估计人数。

```bash
curl -F "file=@speech.wav" "http://127.0.0.1:8081/api/v1/asr/recognize?speaker_count=2"
```

提供 `speaker_count` 时，响应会包含 `diarization` 对象，其中 `requested_speakers` 是请求人数，`observed_speakers` 是分句标注中实际出现的标签数。两者不一致时，状态为 `count_mismatch`，仍返回转写和分句。人数提示有助于聚类，较短的录音仍可能只出现一个标签。

`POST /api/v1/asr/recognize/path?audio_path=example.wav` 识别配置的音频目录中的文件，支持目录内的相对路径和绝对路径。

**响应**:
```json
{
  "success": true,
  "message": "语音识别完成",
  "text": "识别结果文本",
  "sentences": [
    {
      "text": "句子文本",
      "start": 190,
      "end": 1350
    }
  ]
}
```

#### GET /api/v1/asr/health
健康检查

---

### TTS 接口

#### POST /api/v1/tts/synthesize
文本转语音合成

**请求**: JSON
```json
{
  "text": "要合成的文本",
  "speaker": "中文女",
  "speed": 1.0
}
```

**参数说明**:
- `text`: 要合成的文本，去掉首尾空白后须为 1–1000 字符
- `speaker`: 通过 `/api/v1/tts/speakers` 查看可用 ID。省略时优先使用 `中文女`，否则使用第一个配置的音色。
- `speed`: 语速，范围 0.5-2.0（默认 1.0）

**响应**:
```json
{
  "success": true,
  "message": "语音合成完成",
  "text": "要合成的文本",
  "speaker": "中文女",
  "speed": 1.0
}
```

#### POST /api/v1/tts/synthesize/audio
文本转语音，返回音频文件

**请求**: 同上

**响应**: audio/wav 文件

#### GET /api/v1/tts/speakers
获取已配置的说话人列表。读取列表无需加载合成模型。

**响应**:
```json
{
  "speakers": [
    {"id": "中文女", "name": "CosyVoice 示例音色", "language": "中文"}
  ]
}
```

---

### 配置 TTS 音色

如果 CosyVoice 源码内有官方示例录音，可直接试用上面的示例音色。通过 `TTS_SPEAKERS_FILE` 指定 JSON 文件可以改用自己的音色。JSON 键是 API 使用的音色 ID，`wav` 相对于 JSON 所在目录。修改配置后重启服务。

```json
{
  "中文女": {
    "name": "中文女声",
    "language": "中文",
    "wav": "references/female.wav",
    "text": "这里填写参考录音逐字对应的文本。"
  }
}
```

ASR 和 TTS 共享每进程一个推理槽，默认按先到先服务等待，最多 3 个请求，每个最多等待 6 秒。队列已满或等待超时时响应 HTTP 503，并返回 `Retry-After: 1`。等待时间和长度都可以配置，任一个设为 0 即关闭排队。GPU 部署使用一个 Uvicorn worker。

模型运行在独立的子进程中。推理默认最多执行 120 秒，超时请求返回 HTTP 504，服务终止原进程并重新加载 ASR。恢复默认尝试 3 次，首次立即尝试，后续等待 2 秒、4 秒，退避上限为 30 秒。解码、排队和推理分别计算时限。

恢复期间，`/health` 和 `/api/v1/asr/health` 返回 503，`/live` 仍返回 200。`/health` 提供当前恢复次数 `recovery_attempt`。重试耗尽时，`/live` 返回 HTTP 503 和 `restart_required`，可以用作部署端的存活探针。

两个 TTS 合成接口都在解析前限制请求体，默认 16 KiB，超过后返回 HTTP 413。文本长度限制仍为 1000 字符。

### TTS 预热与就绪检查

默认首次合成时加载 TTS。对首次响应有要求时，可在启动前将 `TTS_PRELOAD` 设为 `1`，把模型加载和一次短句合成提前到服务启动阶段。TTS 初始化失败时，ASR 仍可使用。再次尝试加载前至少间隔 15 秒。

默认情况下，TTS 在 5 分钟内连续超时两次，就会暂停接收 TTS 请求。模型恢复成功后开始计算 120 秒冷却。状态保存在 API 进程中，模型子进程重建后仍有效。冷却期间 TTS 请求直接返回 503 和 `Retry-After`，ASR 可继续使用。一次成功合成会清除超时计数。

`GET /api/v1/tts/ready` 在 TTS 就绪时返回 HTTP 200 和 `{"status":"ready"}`。依赖缺失、尚未加载、正在加载、初始化失败、进程恢复或冷却时返回 HTTP 503，并提供对应状态 `disabled`、`cold`、`loading`、`failed`、`recovering` 或 `cooldown`。就绪检查不加载模型，也不占推理槽。

响应头 `X-Request-ID` 可用于查找同一次请求的日志。服务会记录 HTTP 总耗时、排队耗时、音频解码、模型推理和错误类型。项目启动命令使用路由模板记录 HTTP 日志，CosyVoice 的合成文本日志已过滤。

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| ASR_MODEL_PATH | `models/` 下的识别模型 | 识别模型目录 |
| VAD_MODEL_PATH | `models/` 下的 VAD 模型 | 语音活动检测模型目录 |
| PUNC_MODEL_PATH | `models/` 下的标点模型 | 标点模型目录 |
| SPK_MODEL_PATH | `models/` 下的 CAM++ 模型 | 说话人分段模型目录 |
| ASR_DEVICE | 有 CUDA 时为 `cuda:0`，否则为 `cpu` | ASR 运行设备 |
| ASR_ENABLE_DIARIZATION | 0 | 设为 1 后对分句标注说话人 |
| ASR_AUDIO_DIR | 项目下的 `audio/` | 路径识别允许访问的目录 |
| ASR_MAX_AUDIO_BYTES | 26214400 | 单个音频的字节上限 |
| ASR_MAX_AUDIO_SECONDS | 300 | 音频时长上限（秒） |
| TTS_MODEL_PATH | 项目下的 `models/CosyVoice2-0.5B` | TTS 模型目录 |
| TTS_SPEAKERS_FILE | 空 | 音色配置 JSON 文件 |
| TTS_PRELOAD | 0 | 设为 1 后启动时加载并预热 TTS |
| TTS_MAX_BODY_BYTES | 16384 | TTS 合成 JSON 请求体字节上限 |
| INFERENCE_MAX_WAITERS | 3 | 每个进程允许等待的请求数 |
| INFERENCE_WAIT_SECONDS | 6 | 请求等待推理槽的最长时间（秒） |
| INFERENCE_STARTUP_SECONDS | 180 | 模型子进程 ASR 启动时限（秒） |
| INFERENCE_EXECUTION_SECONDS | 120 | 单次模型执行时限（秒），包含首次 TTS 加载 |
| INFERENCE_RECOVERY_ATTEMPTS | 3 | 模型子进程自动恢复的尝试次数 |
| INFERENCE_RECOVERY_BACKOFF_SECONDS | 2 | 恢复失败后首次退避时间（秒） |
| TTS_TIMEOUT_THRESHOLD | 2 | 触发冷却的连续 TTS 超时次数 |
| TTS_TIMEOUT_WINDOW_SECONDS | 300 | 相邻 TTS 超时计入同一序列的最长间隔（秒） |
| TTS_COOLDOWN_SECONDS | 120 | 重复 TTS 超时后的冷却时间（秒） |

## 回归测试

接口和队列测试使用替代模型，无需下载权重或使用 GPU。在已配置的 Windows 环境运行以下命令。

```powershell
uv pip install --python .\venv\tts\Scripts\python.exe -r requirements-test.txt
.\venv\tts\Scripts\python.exe -m unittest discover -s tests -v
```

GitHub Actions 运行同一套测试，验证 Docker 验收脚本的语法，并构建 ASR 镜像来检查应用导入。GPU 实机验收由 `scripts/smoke-docker.sh` 完成。

## 项目结构

```
asr-tts-service/
├── app/
│   ├── main.py           # FastAPI 入口
│   ├── asr/
│   │   ├── __init__.py
│   │   └── service.py    # ASR 服务封装
│   ├── tts/
│   │   ├── __init__.py
│   │   └── service.py    # TTS 服务封装
│   └── api/
│       ├── asr_routes.py # ASR API 路由
│       └── tts_routes.py # TTS API 路由
├── models/                # 模型目录
├── audio/                # 音频目录
├── .env                  # 环境变量
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 模型说明

### ASR 模型
- FunASR Paraformer-large-vad-punc
- 下载来源: ModelScope (iic/...)

### TTS 模型
- CosyVoice2-0.5B
- 下载来源: ModelScope (iic/CosyVoice2-0.5B)
- Windows 环境使用 WeText 进行文本规范化。


## License

MIT
