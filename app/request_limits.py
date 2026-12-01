"""Cap accepted HTTP bodies before multipart or JSON parsing."""

import os

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_AUDIO_BYTES = int(os.getenv("ASR_MAX_AUDIO_BYTES", 25 * 1024 * 1024))
MAX_UPLOAD_BODY_BYTES = MAX_AUDIO_BYTES + 64 * 1024
MAX_TTS_BODY_BYTES = int(os.getenv("TTS_MAX_BODY_BYTES", 16 * 1024))


class RequestBodyLimit:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        path = scope["path"].rstrip("/")
        root = scope.get("root_path", "")
        if root and path.startswith(root + "/"):
            path = path[len(root):]
        if path in ("/api/v1/asr/recognize", "/api/v1/asr/jobs"):
            maximum = MAX_UPLOAD_BODY_BYTES
            detail = f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节"
        elif path in ("/api/v1/tts/synthesize", "/api/v1/tts/synthesize/audio", "/api/v1/tts/synthesize/stream"):
            maximum = MAX_TTS_BODY_BYTES
            detail = f"TTS 请求体不得超过 {maximum} 字节"
        else:
            await self.app(scope, receive, send)
            return

        for key, value in scope["headers"]:
            if key == b"content-length" and value.isdigit() and int(value) > maximum:
                await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > maximum:
                raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)
