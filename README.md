# ASR Service

基于 FunASR 的语音识别服务，使用 Docker + CUDA 部署。

## 模型

- **ASR**: Paraformer-large-vad-punc (220M 参数)
- **VAD**: FSMN VAD
- **标点**: CT-Transformer

## 快速开始

### 1. 下载模型

在有网络的环境下，预先下载模型到 `models/` 目录：

```python
from modelscope import snapshot_download

model_dir = snapshot_download(
    'damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
    cache_dir='./models'
)
```

### 2. 构建和启动

```bash
docker build -t asr-service .
docker compose up -d
```

### 3. 测试

```bash
# 健康检查
curl http://localhost:8000/health

# 识别音频文件
curl -X POST http://localhost:8000/api/v1/asr/recognize \
  -F "file=@test.wav"
```

## API 接口

### POST /api/v1/asr/recognize

上传音频文件进行识别

**请求**: `multipart/form-data`
- `file`: 音频文件

**响应**:
```json
{
  "success": true,
  "message": "Recognition completed",
  "text": "识别结果文本",
  "sentences": [...]
}
```

### GET /health

健康检查

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| ASR_MODEL_PATH | /app/models/... | ASR 模型路径 |
| ASR_DEVICE | cuda:0 | 运行设备 |

## 项目结构

```
asr-tts-service/
├── app/
│   ├── main.py           # FastAPI 入口
│   ├── asr/
│   │   └── service.py    # ASR 服务封装
│   └── api/
│       └── routes.py     # API 路由
├── models/               # 模型目录
├── audio/                # 音频目录
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
