"""
Simplified ASR Service - Single GPU, Single Process
Based on FunASR Paraformer-large-vad-punc model
"""

import os
from typing import Optional, Dict, Any, List

from funasr import AutoModel

# 模型路径配置（与原始参考代码一致）
ASR_MODEL_PATH = os.getenv(
    "ASR_MODEL_PATH",
    "/app/models/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
)
VAD_MODEL_PATH = os.getenv(
    "VAD_MODEL_PATH",
    "/app/models/speech_fsmn_vad_zh-cn-16k-common-pytorch",
)
PUNC_MODEL_PATH = os.getenv(
    "PUNC_MODEL_PATH",
    "/app/models/punc_ct-transformer_cn-en-common-vocab471067-large",
)
SPK_MODEL_PATH = os.getenv(
    "SPK_MODEL_PATH",
    "/app/models/speech_campplus_sv_zh-cn_16k-common",
)

# 默认使用 CPU 或 CUDA
DEFAULT_DEVICE = os.getenv("ASR_DEVICE", "cuda:0")


class ASRService:
    """单 GPU 单进程 ASR 服务"""

    def __init__(self, device: str = DEFAULT_DEVICE):
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载 FunASR 模型"""
        print(f"[ASR] Loading model on {self.device}...", flush=True)
        self.model = AutoModel(
            model=ASR_MODEL_PATH,
            vad_model=VAD_MODEL_PATH,
            punc_model=PUNC_MODEL_PATH,
            spk_model=SPK_MODEL_PATH,
            device=self.device,
            disable_update=True,
        )
        print("[ASR] Model loaded successfully.", flush=True)

    def recognize(self, audio_path: str) -> Dict[str, Any]:
        """
        识别音频文件

        Args:
            audio_path: 音频文件路径

        Returns:
            dict: 包含识别结果的字典
        """
        if self.model is None:
            raise RuntimeError("ASR model not loaded")

        res = self.model.generate(input=audio_path, batch_size_s=300)
        return self._parse_result(res)

    def _parse_result(self, res: Any) -> Dict[str, Any]:
        """解析 FunASR 返回结果"""
        if res is None:
            return {"text": "", "sentences": []}

        sentence_info = []
        text_parts = []

        # 提取 sentence_info
        if isinstance(res, dict):
            sentence_info = res.get("sentence_info") or []
        elif isinstance(res, list) and len(res) > 0:
            if isinstance(res[0], dict):
                sentence_info = res[0].get("sentence_info") or []

        # 合并文本，并清理不需要的字段
        cleaned_sentences = []
        for s in sentence_info:
            txt = s.get("text", "")
            if txt:
                text_parts.append(txt)
            cleaned_sentences.append({
                "text": txt,
                "start": s.get("start", 0),
                "end": s.get("end", 0),
            })

        full_text = "".join(text_parts)

        return {
            "text": full_text,
            "sentences": cleaned_sentences,
        }


# 全局单例
_asr_service: Optional[ASRService] = None


def get_asr_service() -> ASRService:
    """获取或创建 ASR 服务单例"""
    global _asr_service
    if _asr_service is None:
        _asr_service = ASRService()
    return _asr_service
