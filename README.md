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

同步上传符合上述 PCM 规格的裸音频或常规 WAV 时，服务直接读取上传缓冲区。需要 FFmpeg 转换的同步上传和需要在请求结束后继续运行的异步任务会另存临时录音。

裸 PCM16 的末尾必须是完整的双字节采样。收到奇数字节时，同步请求返回 HTTP `400`，已受理的异步任务以 `failed` 结束并记录错误码 `400`。标准 PCM16 WAV 的音频块前后可以带有 `LIST/INFO` 和 `JUNK` 块，服务校验块长度与对齐后直接读取音频。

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

#### POST /api/v1/asr/jobs

异步提交录音转写。上传格式、大小、时长和 `speaker_count` 与同步接口相同。短语音交互与 TTS 并发时，能接受轮询的长录音可直接提交到此接口，避免占用同步推理的排队名额。请求返回 HTTP `202`、`job_id` 和 `Location` 响应头。

```bash
curl -i -F "file=@speech.wav" http://127.0.0.1:8081/api/v1/asr/jobs
curl "http://127.0.0.1:8081/api/v1/asr/jobs/<job_id>"
```

#### GET /api/v1/asr/jobs/{job_id}

用 `Location` 查询任务。`status` 为 `queued` 或 `running` 时继续轮询，可按 `Retry-After` 指定的秒数等待。`succeeded` 的 `result` 与同步响应一致，`failed` 的 `error` 提供 `status_code` 和 `detail`。找不到任务时返回 HTTP `404`。

默认有 8 个任务名额，正在保存录音、排队和执行的任务都占用名额。接口在复制任务录音前预留名额，满载时返回 HTTP `503` 和 `Retry-After: 1`。保存失败或入队前检测到客户端断开，会清理录音并释放名额。成功入队的任务独立运行，转写时使用共享 GPU 推理槽。后台任务额外有一个推理排队名额。完成后的录音临时文件会被删除，结果保存在服务进程中，默认可查询 15 分钟，最多保留最近 64 份。服务会主动清理超过保留期的结果。重启会清空任务状态。

已接收的任务会在等待预算内等模型子进程恢复，再开始推理。默认预算是从受理到开始模型推理的 300 秒，包含后台排队、解码和等待 GPU。在期限内未开始推理的任务标为 `failed`，`error.status_code` 为 `408`，并释放后台队列名额。已进入推理的任务使用单独的推理时限。

后台任务解码成功后即把临时录音交给独立线程删除，用内存中的采样等待推理。异步任务和需要 FFmpeg 解码的同步上传共用暂存容量。每个服务进程的预留、使用中和待清理录音合计达到任务名额的两倍（默认 16 份）时，需要暂存的新请求返回 `503` 和 `Retry-After: 1`。可直接解码的同步 WAV 和 PCM 仍可处理。

临时录音被其他程序占用时，服务会保留其容量名额并退避重试，单次重试间隔最长 30 秒。任务状态和转写结果可正常查询。任务工作线程停止后，关停流程最多再等 1 秒清理录音。下次使用同一暂存目录启动时，服务会回收遗留的完整或部分上传，并跳过其他服务进程仍在使用的录音。

多个实例共用暂存目录时，启动扫描最多等待目录锁 10 秒，超时会报告启动失败。上传最多等待目录锁 0.5 秒，期间会检查客户端断开，等待超时返回 HTTP `503` 和 `Retry-After: 1`。

#### DELETE /api/v1/asr/jobs/{job_id}

取消尚未开始推理的任务，返回 HTTP `200` 和 `status: "canceled"`。可以重复取消，或通过查询接口读取该状态。排队中的任务被取消或过期时，服务先更新状态并释放名额，再删除临时录音。删除期间其他请求可查询状态、提交新任务。已经开始解码的录音在预处理退出后清理。任务已开始推理或已结束时返回 `409`。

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

验证码、工单号和编号等中文标签后的数字会逐位朗读，字母数字编号会分开读出。例如 `验证码290617` 会读作“验证码二九零六一七”，`编号 AX204` 会读作“编号 A X 二零四”。这一处理应用于各语音合成接口，JSON 返回原始文本。金额、日期和百分比沿用模型的原有读法。

**请求**: 同上

**响应**: audio/wav 文件

设置 `TTS_WAV_SEGMENTED=1` 后，48 字及以上的文本可在合适的标点处切分。每段完成后，如果已有请求排队，整段合成会先让出推理槽，随后继续合成并返回一个 WAV。分段可能改变语句停顿。客户端断线后，排队中的请求会取消，正在合成的请求会在模型能安全退出时停止。模型清理当前请求后释放推理槽。首次获得推理槽后的总时限包含分段间的等待。

合成的每一段会校验采样格式和数据长度，再按顺序追加到最终 WAV。遇到空音频、数据截断或段间格式变化时，该请求返回错误；客户端只在完整 WAV 就绪后收到音频。

#### POST /api/v1/tts/synthesize/stream

流式合成。请求字段与 WAV 接口相同，语速支持 `1.0`。首块音频就绪后，接口开始传输原始 PCM，可边接收边播放。响应头 `X-Audio-Format`、`X-Audio-Sample-Rate` 和 `X-Audio-Channels` 给出 `s16le`、采样率和声道数。当前模型输出 24 kHz 单声道。HTTP 分块边界可以落在两个采样字节之间，播放器需要保留余下的字节。

实时配置可以用 `TTS_STREAM_FLOW_STEPS=8` 减少流式音频块的声学迭代。整段 WAV 和流式收尾仍使用模型原有的 10 步。降低步数可能改变音质，建议先用实际业务文本试听。

```bash
curl --no-buffer -H 'Content-Type: application/json' \
  -d '{"text":"这段语音会逐块返回。"}' \
  http://127.0.0.1:8081/api/v1/tts/synthesize/stream -o tts.pcm
ffmpeg -f s16le -ar 24000 -ac 1 -i tts.pcm tts.wav
```

首块音频前的错误仍返回 JSON 和相应的 HTTP 状态码。传输开始后发生故障时，连接会提前结束，客户端应将截断当作未完成。每次写入客户端默认最多等待 10 秒，待发送缓冲区最多保留 8 块音频。客户端在排队时断开会取消等待。模型已开始合成时，客户端断开、写入超时或缓冲区满会通知模型在安全边界停止。模型清理当前请求后才释放推理槽，超过硬截止时仍会触发进程恢复。

#### WebSocket /api/v1/tts/synthesize/duplex

把大模型每次新增的文本送入同一次 CosyVoice2 推理，同时接收可播放的音频。每个连接合成一条回答。收到 `ready` 后开始发送，音色可用查询参数 `speaker` 指定。普通文本随到随送。验证码、工单号等字段可以跨帧，服务会暂存可能属于编号的末尾文本，直到能确定读法或收到 `end`。例如依次发送“验证”“码00”“1234。”，模型收到“验证码零零一二三四。”。金额、日期等沿用模型原有读法，`<|…|>` 控制标记完整传入模型。短回答的首块音频可能在 `end` 后才就绪。

服务接受连接并发送 `ready` 共用一次写入时限（默认 10 秒）。握手或首帧发送超时时，服务结束该请求，模型尚未开始合成。

可按连接指定 `prompt_mode`。默认的 `zero_shot` 同时使用参考文本和参考音频。遇到句首多读参考语尾音时，可以使用 `/api/v1/tts/synthesize/duplex?prompt_mode=cross_lingual`。这是 CosyVoice2 提供的推理模式，中文也可以使用。它保留声学模型的参考音色，省去语言模型的参考提示，合成音色与参考录音的相似度可能降低。

| 方向 | 帧 | 含义 |
| --- | --- | --- |
| 服务端 → 客户端 | `{"type":"ready","request_id":"…"}` | 可以开始发送文本 |
| 客户端 → 服务端 | `{"type":"text","text":"您好"}` | 本次新增的文字，按顺序发送，保留词间空格 |
| 客户端 → 服务端 | `{"type":"end"}` | 文本已发完，继续接收音频 |
| 服务端 → 客户端 | `{"type":"audio","format":"s16le","sample_rate":24000,"channels":1}` | 首个二进制帧之前的音频格式 |
| 服务端 → 客户端 | 二进制帧 | 单声道 PCM，按接收顺序播放 |
| 服务端 → 客户端 | `{"type":"done"}` 或 `{"type":"error","status":503,"detail":"…"}` | 完整结束或失败，随后关闭连接 |

每条回答最多 1000 个字符，相邻输入帧最多间隔 15 秒。累计有 4 个可送入模型的非空白字符后，服务才申请推理槽。比如只发了“验证码00”时，其他请求仍可使用 GPU。收到 `end` 会提交剩余文本，短回答也能合成。推理开始后仍会占槽等后续输入。生成途中可以关闭 WebSocket 取消本次合成。只有收到 `done` 才算完整。队列繁忙或模型冷却时，`error` 帧中的 `retry_after_seconds` 表示建议等待的秒数。

Python 客户端 `app.duplex_client.speak` 接收大模型的异步文本迭代器。播放器提供三个回调：`write_pcm(data, rate)` 异步接收 PCM，`clear()` 同步丢弃已排队的声音，`drain()` 等待设备播完。默认收到首块就交付；例如设 `start_buffer_ms=220`，会在首块到达后多等 220 毫秒再开始，后续块直接交付。回调应避免阻塞事件循环。

WebSocket 连上后，客户端最多等待 `ready_timeout` 秒接收 `ready`（默认 10 秒）。超时会结束连接，并关闭支持 `aclose()` 的上游文本迭代器。

发出 `end` 后，客户端每次最多等待 `audio_idle_timeout` 秒接收下一块 PCM 或 `done`（默认 150 秒）。每块 PCM 都会重新计时，播放回调和设备排空的耗时单独计算。超时会触发 `TimeoutError` 并调用已配置的 `stop_playback`。

模型读完全部输入并生成音频后，服务端才发送 `done`。如果输入仍在产生时对端提前返回 `done`，客户端会报告本轮合成不完整，关闭上游文本流并调用已配置的 `stop_playback`。

```python
import asyncio
from contextlib import suppress
from app.duplex_client import speak

# 在对话事件循环中保留当前这一轮的 Task。
loop = asyncio.get_running_loop()
turn = asyncio.create_task(speak(deltas, player.write_pcm, stop_playback=player.clear,
                                 drain_playback=player.drain, start_buffer_ms=220))

# 由应用已有的语音起点检测触发此回调，同时开始采集新一轮录音。
def on_speech_start():
    loop.call_soon_threadsafe(turn.cancel)

# 正常播完或被打断后回收任务；合成或网络错误会继续向上抛出。
with suppress(asyncio.CancelledError):
    await turn
```

在用户开口时取消当前轮，录音完成后即可向 `POST /api/v1/asr/recognize` 提交新录音。需要一边完整播报、一边转写时，可在第二个 PowerShell 窗口运行 `.\scripts\start-local.ps1 -CpuAsr`。该实例默认监听 `127.0.0.1:8082`，只提供 ASR 和健康检查；主服务继续在原端口处理 TTS。客户端把需要并行处理的录音提交到第二个端口。该模式会在内存中另载一套 ASR 模型，适合有空余内存和 CPU 的机器。

短对话可设置 `TTS_DUPLEX_LOW_LATENCY=1` 并重启服务。该配置在双向流中跳过未使用的文本词表预测，非收尾音频块最多用 8 步做声学转换，收尾仍用模型原有的 10 步。较长回答或大模型中途停顿时，播放空档可能增加。可用下方双向流回放脚本与默认配置对比后选择。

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

ASR 的文件复制与解码占用独立的 CPU 预处理槽，默认可同时处理两项，最多等待 0.5 秒。对于常见的 16 kHz、单声道、16 位 PCM WAV，以及同规格的小端裸 PCM 文件，服务直接读取采样。需要重采样、混音或使用其他编码和布局时，由 FFmpeg 解码。解码完成后才进入 ASR 和 TTS 共享的单 GPU 推理队列。已有后台任务等待时，最多让 3 个前台请求先获得 GPU，随后给后台任务一次机会。前台通常在 ASR 和 TTS 间交替，同类按入队顺序执行。普通转写中，至多连续处理两条 10 秒以内的短录音。如果等待中的 TTS 距离排队截止不到 0.5 秒，就先执行 TTS。

同步和流式接口使用前台队列，默认最多 3 个等待名额，每个最多等待 8 秒。预处理繁忙、推理队列已满或等待超时时响应 HTTP 503，并返回 `Retry-After: 1`。需要在 6 秒后更早返回繁忙时，可设 `INFERENCE_WAIT_SECONDS=6`。将同步等待时间或长度设为 0 可以关闭同步排队。GPU 部署使用一个 Uvicorn worker。

同步 ASR 和仅返回合成信息的 TTS 请求在排队时收到客户端断开通知，会释放排队名额。仅返回合成信息的 TTS 请求在推理中断开时，模型会在安全边界停止，清理后释放推理槽。同步 ASR 在复制上传文件时也会逐块检查断开通知。同步请求在解码中断开，或后台任务在解码时被取消或到期，服务会停止读取 WAV 或终止对应的 FFmpeg 进程，随后释放预处理槽。已进入模型的识别继续执行至完成或超时。

模型运行在独立的子进程中。推理默认最多执行 120 秒。JSON、WAV 及流式合成接近截止时会尝试在生成 token 或开始声学转换前退出，成功清理后原进程可继续处理请求。超时发生在 HTTP 响应开始前会返回 504，已开始传输的 HTTP 音频会提前结束，WebSocket 则发送状态为 504 的错误帧。超过硬截止时，服务终止原进程并重新加载 ASR。恢复默认尝试 3 次，首次立即尝试，后续等待 2 秒、4 秒，退避上限为 30 秒。解码、排队和推理分别计算时限。

实时对话部署可设置 `INFERENCE_INTERACTIVE_GRACE_SECONDS=0.12`。空闲时，新来的 TTS 可短暂等待尚在解码的短 ASR。短 ASR 可直接获得空闲执行槽，即使等待名额已用完。队列中，流式合成可以有条件地优先于已等待的整段合成，连续最多一次。已经开始的推理会继续执行。异步转写与实时对话同时运行时，可将 `INFERENCE_FOREGROUND_BURST` 设为 1，让已在等待的后台任务更早获得推理槽。实时配置会给整段合成至少 36 秒排队时间，可用 `INFERENCE_FULL_TTS_WAIT_SECONDS` 覆盖。

在实时配置下，如果短 ASR 运行后还有优先名额，队首的中等 ASR 可以使用一次，前提是所有等待中的 TTS 距离排队截止都超过 1 秒。中等 ASR 指超过 10 秒、最多 30 秒且未开启说话人分离的同步录音。它默认沿用同步排队时限。需要多等一会儿以吸收已开始的 TTS 时，可以单设 `INFERENCE_MEDIUM_ASR_WAIT_SECONDS=12`。全局关闭同步排队时，这个设置不会开启排队。

以下是短对话与中等同步转写混跑的本地配置，使用默认的前台优先次数 3、短 ASR 优先次数 2。

```powershell
$env:TTS_DUPLEX_LOW_LATENCY = "1"
$env:INFERENCE_INTERACTIVE_GRACE_SECONDS = "0.12"
$env:INFERENCE_MEDIUM_ASR_WAIT_SECONDS = "12"
.\scripts\start-local.ps1
```

恢复期间，`/health` 和 `/api/v1/asr/health` 返回 503，`/live` 仍返回 200。`/health` 提供当前恢复次数 `recovery_attempt`。重试耗尽时，`/live` 返回 HTTP 503 和 `restart_required`，可以用作部署端的存活探针。

所有 TTS 合成接口都在解析前限制请求体，默认 16 KiB，超过后返回 HTTP 413。文本长度限制为 1000 字符。

### TTS 预热与就绪检查

默认首次合成时加载 TTS。对首次响应有要求时，可在启动前将 `TTS_PRELOAD` 设为 `1`，把模型加载和一次短句合成提前到服务启动阶段。TTS 初始化失败时，ASR 仍可使用。再次尝试加载前至少间隔 15 秒。

启用预热时，如果 TTS 初始化失败但模型子进程仍然健康，服务会等推理槽空闲后在同一子进程内最多再尝试两次。每次加载失败后至少间隔 15 秒。前台请求先尝试且失败时，后台按新的冷却截止时间等待，只有后台真正执行加载才占用它的重试次数。初始化冷却期间，就绪探针和合成请求返回 503，`Retry-After` 表示距离下次允许加载的剩余秒数。次数耗尽后探针继续报告 `failed`，修正故障后可通过合成请求再次加载。未启用预热时，仍由合成请求触发加载。

启用预热后，模型子进程意外退出时先恢复 ASR，再等冷却结束、推理槽空闲且队列为空时预热 TTS。仅轮询 TTS 就绪接口的客户端也能等到模型就绪。如果请求先到，首次合成会直接加载 TTS。预热开始后会占用单 GPU 推理槽，期间到达的请求按现有规则排队。如果预热本身导致进程超时或退出，服务会恢复 ASR，并留待下一次合成请求加载 TTS。

在 CUDA 上使用随项目适配的原版 CosyVoice2-0.5B 配置时，服务从 Qwen 配置构建网络，直接加载最终推理权重，跳过基础权重的重复读取和训练用判别器的构建。LLM、Flow 和声码器均由 CosyVoice 加载并严格校验参数键和形状。可按请求 ID 查看 `tts_model_config`、`tts_frontend_load` 和 `tts_checkpoint_load` 三段耗时。CPU 和自定义 YAML 配置沿用 CosyVoice 原有加载方式。

默认 CTTransformer 标点模型首次启动时会为 Jieba 用户词典计算词频并写入本地缓存，这次启动需要额外时间。之后启动或恢复时复用词频。用户词典、基础词典、Jieba 或 Python 缓存版本变化后会重新生成，缓存校验失败时也会重建。缓存目录不可写时使用原始词典。

默认情况下，TTS 在 5 分钟内连续两次超过硬截止，就会暂停接收 TTS 请求。模型恢复成功后开始计算 120 秒冷却。状态保存在 API 进程中，模型子进程重建后仍有效。冷却期间 TTS 请求直接返回 503 和 `Retry-After`，ASR 可继续使用。一次成功合成会清除超时计数。

`GET /api/v1/tts/ready` 在 TTS 就绪时返回 HTTP 200 和 `{"status":"ready"}`。依赖缺失、尚未加载、正在加载、初始化失败、进程恢复或冷却时返回 HTTP 503，并提供对应状态 `disabled`、`cold`、`loading`、`failed`、`recovering` 或 `cooldown`。就绪检查不加载模型，也不占推理槽。

响应头 `X-Request-ID` 可用于查找同一次请求的日志。服务会记录 HTTP 总耗时、排队耗时、音频解码、模型推理、流式 TTS 首块耗时和错误类型。非流式 TTS 还会记录模型就绪开销、模型生成、WAV 编码和进程间传输开销。后台转写沿用提交请求的 ID。项目启动命令使用路由模板记录 HTTP 日志，CosyVoice 的合成文本日志已过滤。

HTTP 日志的 `delivery=complete` 表示服务端已写完响应，`delivery=incomplete` 表示响应未写完，`delivery=client_disconnected` 表示服务端收到客户端断开通知。统计流式 TTS 的完整响应时同时检查 `status=200` 和 `delivery=complete`。可按请求 ID 查找 `tts_stream_delivery` 中的具体中断原因。

TTS 预热、整段合成和流式合成都会记录 `tts_progress`，其中 `phase` 标记模型加载、语音 token 生成、声学特征转换、声码器或音频编码。发生执行超时时，`model_timeout` 记录仍在进行的阶段、最后一条进度及距该进度的时间。CUDA 环境中若有 `nvidia-smi`，临近执行截止和触发超时时会异步采集整张 GPU 的显存使用与利用率。用 `trigger=before_deadline` 查看恢复前的采样。`trigger=at_timeout` 的采样可能与模型恢复重叠。进度日志按请求 ID 关联，只记录阶段与异常类型。

语音 token 线程出现异常时，主推理会终止本次合成并清理该请求的模型状态。首块音频前会返回 HTTP 500，传输开始后的故障会中断 PCM 流。可用 `X-Request-ID` 关联 `tts_tokens` 阶段的异常和 `tts_stream_delivery` 记录。

声学转换或声码器异常退出时，语音 token 生成会在下一个可退出的 token 边界停止。如果线程仍在运行，`tts_token_cleanup` 会记录等待。该线程退出并清理本次状态后才释放推理槽。清理期间继续使用本次推理原有的执行时限。

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| ASR_MODEL_PATH | `models/` 下的识别模型 | 识别模型目录 |
| VAD_MODEL_PATH | `models/` 下的 VAD 模型 | 语音活动检测模型目录 |
| PUNC_MODEL_PATH | `models/` 下的标点模型 | 标点模型目录 |
| ASR_DICTIONARY_CACHE_DIR | `~/.cache/asr-tts-service/jieba` | 标点模型的 Jieba 词频缓存，使用服务账户可写的持久目录可在重启后复用 |
| SPK_MODEL_PATH | `models/` 下的 CAM++ 模型 | 说话人分段模型目录 |
| ASR_DEVICE | 有 CUDA 时为 `cuda:0`，否则为 `cpu` | ASR 运行设备 |
| ASR_ONLY | 0 | 设为 1 时仅注册 ASR 和服务状态路由，并跳过 TTS 预热 |
| ASR_ENABLE_DIARIZATION | 0 | 设为 1 后对分句标注说话人 |
| ASR_AUDIO_DIR | 项目下的 `audio/` | 路径识别允许访问的目录 |
| ASR_MAX_AUDIO_BYTES | 26214400 | 单个音频的字节上限 |
| ASR_MAX_AUDIO_SECONDS | 300 | 音频时长上限（秒） |
| ASR_PREPROCESS_SLOTS | 2 | 文件复制和音频解码的并发上限 |
| ASR_PREPROCESS_WAIT_SECONDS | 0.5 | 同步请求等待预处理槽的最长时间（秒） |
| ASR_MAX_PENDING_JOBS | 8 | 保存录音、等待及执行中的异步任务总数上限 |
| ASR_JOB_SPOOL_DIR | 系统临时目录下的服务专用子目录 | 本地录音暂存目录，需支持操作系统文件锁。Linux 下由服务用户独占读写（权限 0700），Windows 下使用服务账户的私有目录 |
| ASR_MAX_JOB_RESULTS | 64 | 保留的已完成或失败任务数上限 |
| ASR_JOB_RESULT_TTL_SECONDS | 900 | 任务结果保留时间（秒） |
| ASR_JOB_WAIT_SECONDS | 300 | 从异步任务受理到开始模型推理的最长时间（秒） |
| TTS_MODEL_PATH | 项目下的 `models/CosyVoice2-0.5B` | TTS 模型目录 |
| TTS_SPEAKERS_FILE | 空 | 音色配置 JSON 文件 |
| TTS_PRELOAD | 0 | 设为 1 后在启动时预热 TTS，模型子进程恢复后在空闲时再次预热 |
| TTS_MAX_BODY_BYTES | 16384 | TTS 合成 JSON 请求体字节上限 |
| TTS_STREAM_WRITE_SECONDS | 10 | 流式 TTS 单次向客户端写入的时限（秒） |
| TTS_STREAM_FLOW_STEPS | 10 | 非收尾流式音频块的声学迭代步数，范围 6–10 |
| TTS_DUPLEX_LOW_LATENCY | 0 | 双向流短对话配置，启用后省去未使用的文本预测，非收尾声学迭代最多 8 步 |
| TTS_COMPACT_PROJECTIONS | 0 | 显存紧张时可设为 1 并重启服务。模型加载后以 FP16 保存原本就按 FP16 计算的 Qwen2 解码层线性投影，本地 CosyVoice2 模型约节省 676 MiB 常驻权重显存。首次加载仍需容纳原始权重。 |
| INFERENCE_MEDIUM_ASR_WAIT_SECONDS | 跟随 INFERENCE_WAIT_SECONDS | 中等同步 ASR 的排队时限（秒），0 表示不排队 |
| TTS_WAV_SEGMENTED | 0 | 设为 1 后，长 WAV 在可用的语句边界允许排队请求先执行 |
| INFERENCE_MAX_WAITERS | 3 | 每个进程允许等待的请求数 |
| INFERENCE_WAIT_SECONDS | 8 | 请求等待推理槽的最长时间（秒） |
| INFERENCE_INTERACTIVE_GRACE_SECONDS | 0 | 启用流式优先时，空闲队列为同时到达的短 ASR 保留的时间（秒） |
| INFERENCE_FULL_TTS_WAIT_SECONDS | 普通配置跟随 `INFERENCE_WAIT_SECONDS`，实时配置至少 36 秒 | 整段 TTS 接口的排队时限（秒），显式设为 0 时关闭整段 TTS 排队 |
| INFERENCE_FOREGROUND_BURST | 3 | 后台任务等待期间允许优先执行的前台请求数，设为 0 时后台优先 |
| INFERENCE_SHORT_ASR_BURST | 2 | 前台 TTS 等待期间可连续优先执行的短 ASR 数，设为 0 时关闭短录音优先 |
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

### Windows 本机 GPU 压测

为脚本提供含清晰语音的 16 kHz 单声道 PCM16 WAV。它会在本机临时端口启动服务并预热 TTS，每轮同时发出两个短 ASR、一个中等 ASR、一个长 ASR 和两个 TTS 请求。报告记录每种请求的结果、成功请求延迟 P95、队列满与等待超时。`--extended` 会额外检查异步转写和流式 TTS 的首块音频。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py .\audio\smoke-asr.wav --rounds 3 --extended --report .\tmp\benchmark.json
```

对比两个版本时，使用相同的 WAV、轮数和队列配置。`--async-long` 把每轮的长录音改为异步任务，报告同时记录提交耗时和从提交到获得转写结果的耗时。可用 `--short-wav` 提供独立的短录音。`--app-dir` 可指定另一个含 `app/` 的代码目录，沿用当前项目的环境和模型。

用 `--medium-mode async` 也把中等录音改为异步。`--medium-mode compare` 在同一轮预热后交替测试中等录音的同步和异步提交方式，`--rounds` 表示每种方式的轮数。两种方式使用相同音频、GPU 和队列配置。对于批量上传，可直接使用异步接口保留任务 ID，按 `Retry-After` 轮询结果。

固定中等录音走 `sync` 或 `async` 后，可用 `--compare-short-asr` 在同一个已预热的服务上交替比较普通调度和短录音优先。报告按策略统计完成数、各类超时和延迟。

使用 `--compare-wav-segmentation` 在同一个预热服务上交替测试两种 WAV 模式。脚本等长 WAV 进入推理后，再提交一条短转写和一条异步转写。报告记录 WAV 片段数、让槽后等待时间和转写完成情况。可用 `--tts-text` 指定含标点的长文本，并用 `--short-wav` 指定短录音。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py .\audio\smoke-asr.wav --compare-wav-segmentation --rounds 3 --report .\tmp\benchmark-wav-segmentation.json
```

要测大模型供字速度对播放的影响，先启动本地服务，再用同一句话运行下面两次回放。脚本按每两字 120 毫秒发送文本，第二次在中途额外停 2 秒。`first_ms` 是第一段文字发出至收到首块 PCM 的耗时。`stall_total_ms` 和 `stall_max_ms` 按首块到达就播放、后续音频按时长累积来估算总断音时间和最长单次断音；不包括播放器和音频设备的延迟。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-duplex.py "您好，您的预约已经确认，请在明天下午三点到前台办理。"
.\venv\tts\Scripts\python.exe .\scripts\benchmark-duplex.py "您好，您的预约已经确认，请在明天下午三点到前台办理。" --pause 2 --wav .\tmp\paused.wav
```

定位长回答断音时，加 `--trace-chunks`。脚本会用 `?trace_chunks=true` 连接，每个二进制音频帧之后多收一个 `chunk_timing` 事件。`index` 从 0 开始，`generated_ms` 是模型进程备好该块 PCM 的时刻，`sent_ms` 是服务端完成 WebSocket 写入的时刻，两者均相对服务端连接开始。`arrival_ms` 使用客户端时钟。跨机器比较时，看同一侧相邻块的间隔。`worker_stall_total_ms`、`server_stall_total_ms` 和 `stall_total_ms` 分别按这三个时间点估算累计播放空档；`max_model_to_send_ms` 给出单块从模型侧就绪到服务端写完的最大耗时。

验证起始文字停顿是否阻塞 ASR 时，可用以下命令。将 WAV 路径换成一段不超过 10 秒的本地语音。脚本发送前两个字后暂停 8 秒，同时向同一服务提交 ASR，在 `concurrent_asr` 中记录 HTTP 状态和耗时。此选项使用 `requirements-test.txt` 中的 httpx。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-duplex.py "您好，请到前台办理预约。" --pause-after-first --pause 8 --asr-wav .\audio\short.wav --trace-chunks
```

另开 CPU 转写实例后，可用同一次回放比较立即起播和延迟起播的预计断音，并记录 CPU 接口的实际响应耗时。

`connect_to_first_audio_ms` 从发起 WebSocket 连接算到收到第一块 PCM，包含握手和等待 `ready`。使用 `--asr-wav` 时，查看 `concurrent_asr.outcome` 核对转写结果。TTS 完成而转写失败时，脚本仍输出本次音频测量结果，随后以退出码 1 结束。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-duplex.py "您好，请到前台办理预约。" --start-buffer-ms 220 --asr-wav .\audio\short.wav --asr-url http://127.0.0.1:8082/api/v1/asr/recognize
```

使用 `--compare-stream-flow-steps` 会分别启动并预热两个配置，在同一台机器和同一条文本上记录首块音频、首次声学转换和总耗时。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py --compare-stream-flow-steps 10 8 --rounds 3 --report .\tmp\benchmark-stream-flow.json
```

批量试听可用 `--tts-text-file` 提供 UTF-8 文本，每行一条。加上 `--listening-dir` 后，脚本保存 A/B WAV、样本清单和单独的答案文件，并用本机 ASR 回转写。试听时先打开 `manifest.json` 看原文和文件名，再用 `answer-key.json` 查看步数。回转写可以辅助发现读音差异，音色与语调仍需试听判断。

测量中的截断响应会记为 `incomplete_response`。脚本保留已测结果，写完 JSON 报告后以非零状态退出。试听清单只列出两份音频都完整的样本对。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py --compare-stream-flow-steps 10 8 --tts-text-file .\texts.txt --listening-dir .\tmp\listening-10-8 --rounds 1 --report .\tmp\quality-10-8.json
```

用 `--compare-wait-seconds 6 8` 在同一次预热后交替比较两种同步排队上限。`--rounds` 表示每种上限的轮数。对比时保持录音、TTS 文本和并发数一致，结合完成数和成功请求的端到端 P95 判断。异步任务收到 `202` 后，压测会继续等到任务完成，再计入完成数。可用 `--tts-text` 模拟实际业务的合成文本。

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py .\audio\smoke-asr.wav --async-long --medium-mode async --compare-wait-seconds 6 8 --rounds 5 --report .\tmp\benchmark_queue_6v8.json
```

```powershell
.\venv\tts\Scripts\python.exe .\scripts\benchmark-local.py .\audio\smoke-asr.wav --rounds 5 --async-long --medium-mode compare --extended --report .\tmp\benchmark-medium.json
```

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
