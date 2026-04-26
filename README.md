测试测试
# ASR-TTS Service

基于 FunASR 的语音识别 + CosyVoice2 语音合成服务，使用 Docker + CUDA 部署。

## 功能特性

### ASR 语音识别
- **模型**: Paraformer-large-vad-punc (220M 参数)
- **VAD**: FSMN VAD
- **标点**: CT-Transformer

### TTS 语音合成
- **模型**: CosyVoice2-0.5B
- **说话人**: 中文女、中文男、日语女、韩语女
- **文本规范化**: ttsfrd

## 快速开始

### 1. 下载模型

```bash
# 进入容器
docker exec -it asr /bin/bash

# 下载 ASR 模型
python -c "
from modelscope import snapshot_download
snapshot_download('damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch', cache_dir='./models')
snapshot_download('damo/speech_fsmn_vad_zh-cn-16k-common-pytorch', cache_dir='./models')
snapshot_download('damo/punc_ct-transformer_cn-en-common-vocab471067-large', cache_dir='./models')
snapshot_download('damo/speech_campplus_sv_zh-cn-16k-common', cache_dir='./models')
"

# 下载 TTS 模型
python -c "
from modelscope import snapshot_download
snapshot_download('iic/CosyVoice2-0.5B', cache_dir='./models')
snapshot_download('iic/CosyVoice-ttsfrd', cache_dir='./models')
"
```

### 2. 构建和启动

```bash
# 构建镜像
docker build -t asr-tts-service .

# 启动容器
docker run -d \
  --gpus all \
  --name asr \
  --network host \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/audio:/app/audio \
  -v $(pwd)/app:/app/app \
  -e CUDA_VISIBLE_DEVICES=0 \
  asr-tts-service tail -f /dev/null

# 启动服务
docker exec -it asr bash -c "cd /app && uvicorn app.main:app --host 0.0.0.0 --port 8081"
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

**支持格式**: wav, mp3, pcm, m4a, flac, ogg, aac, webm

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
- `text`: 要合成的文本（必填）
- `speaker`: 说话人，可选值：
  - `中文女` - 中文女声（默认）
  - `中文男` - 中文男声
  - `日语女` - 日语女声
  - `韩语女` - 韩语女声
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
    {"id": "中文女", "name": "中文女声", "language": "中文"},
    {"id": "中文男", "name": "中文男声", "language": "中文"},
    {"id": "日语女", "name": "日语女声", "language": "日语"},
    {"id": "韩语女", "name": "韩语女声", "language": "韩语"}
  ]
}
```

---

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| ASR_MODEL_PATH | /app/models/... | ASR 模型路径 |
| ASR_DEVICE | cuda:0 | ASR 运行设备 |
| TTS_MODEL_PATH | /app/models/CosyVoice2-0.5B | TTS 模型路径 |
| TTSFRD_PATH | /app/models/CosyVoice-ttsfrd | TTSFRD 资源路径 |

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
- 下载来源: ModelScope (damo/...)

### TTS 模型
- CosyVoice2-0.5B
- 下载来源: ModelScope (iic/CosyVoice2-0.5B)
- 文本规范化资源: ModelScope (iic/CosyVoice-ttsfrd)

## 已知问题

详见 [报错](报错.md) 文件

## License

MIT
