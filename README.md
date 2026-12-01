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

可用 `modelscope download --model <模型ID> --local_dir models/<模型名>` 指定目标目录。

### 2. 启动

有 NVIDIA GPU 容器运行环境时，从项目根目录构建并启动 **ASR 镜像**。容器默认在本机端口 8081 提供服务，等待健康检查通过后即可上传音频。

```bash
docker compose up --build --wait
curl http://127.0.0.1:8081/health
```

已配置本项目 Windows 虚拟环境时，从 PowerShell 运行同一个 API。使用同时装有 FunASR 与 CosyVoice2 的 `venv/tts` 环境。

```powershell
. .\venv\set-local-env.ps1
.\venv\tts\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8081 --workers 1
```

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
获取可用说话人列表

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

如果 CosyVoice 源码内有官方示例录音，可直接试用上面的示例音色。通过 `TTS_SPEAKERS_FILE` 指定 JSON 文件可以改用自己的音色。JSON 键是 API 使用的音色 ID，`wav` 相对于 JSON 所在目录。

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

ASR 和 TTS 共享每进程一个推理槽。繁忙时响应 HTTP 503，并返回 `Retry-After: 1`。GPU 部署使用一个 Uvicorn worker。

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| ASR_MODEL_PATH | `models/` 下的识别模型 | 识别模型目录 |
| VAD_MODEL_PATH | `models/` 下的 VAD 模型 | 语音活动检测模型目录 |
| PUNC_MODEL_PATH | `models/` 下的标点模型 | 标点模型目录 |
| SPK_MODEL_PATH | `models/` 下的 CAM++ 模型 | 说话人分段模型目录 |
| ASR_DEVICE | 有 CUDA 时为 `cuda:0`，否则为 `cpu` | ASR 运行设备 |
| ASR_AUDIO_DIR | 项目下的 `audio/` | 路径识别允许访问的目录 |
| ASR_MAX_AUDIO_BYTES | 26214400 | 单个音频的字节上限 |
| ASR_MAX_AUDIO_SECONDS | 300 | 音频时长上限（秒） |
| TTS_MODEL_PATH | 项目下的 `models/CosyVoice2-0.5B` | TTS 模型目录 |
| TTS_SPEAKERS_FILE | 空 | 音色配置 JSON 文件 |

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
