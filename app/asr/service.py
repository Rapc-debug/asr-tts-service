"""
Simplified ASR Service - Single GPU, Single Process
Based on FunASR Paraformer-large-vad-punc model
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
from funasr import AutoModel
from app.asr.dictionary import punctuation_options

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
ASR_MODEL_PATH = os.getenv(
    "ASR_MODEL_PATH",
    str(MODELS_DIR / "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
)
VAD_MODEL_PATH = os.getenv(
    "VAD_MODEL_PATH",
    str(MODELS_DIR / "speech_fsmn_vad_zh-cn-16k-common-pytorch"),
)
PUNC_MODEL_PATH = os.getenv(
    "PUNC_MODEL_PATH",
    str(MODELS_DIR / "punc_ct-transformer_cn-en-common-vocab471067-large"),
)
SPK_MODEL_PATH = os.getenv(
    "SPK_MODEL_PATH",
    str(MODELS_DIR / "speech_campplus_sv_zh-cn_16k-common"),
)

# 默认使用 CPU 或 CUDA
DEFAULT_DEVICE = os.getenv("ASR_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
DIARIZATION_ENABLED = os.getenv("ASR_ENABLE_DIARIZATION", "0").strip().lower() in {
    "1", "true", "yes", "on",
}


class ASRService:
    """单 GPU 单进程 ASR 服务"""

    def __init__(self, device: str = DEFAULT_DEVICE, *, diarization: bool = DIARIZATION_ENABLED):
        self.device = device
        self.diarization = diarization
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载 FunASR 模型"""
        spk_model = SPK_MODEL_PATH if self.diarization else None
        paths = [ASR_MODEL_PATH, VAD_MODEL_PATH, PUNC_MODEL_PATH]
        if spk_model is not None:
            paths.append(spk_model)
        for path in paths:
            if not Path(path).is_dir():
                raise FileNotFoundError(f"ASR 模型目录不存在: {path}")
        print(f"[ASR] 正在加载模型到 {self.device}...", flush=True)
        self.model = AutoModel(
            model=ASR_MODEL_PATH,
            vad_model=VAD_MODEL_PATH,
            punc_model=PUNC_MODEL_PATH,
            spk_model=spk_model,
            device=self.device,
            disable_update=True,
            disable_pbar=True,
            **punctuation_options(Path(PUNC_MODEL_PATH)),
        )
        print("[ASR] 模型加载完成.", flush=True)

    def recognize(self, audio_path: str | np.ndarray, *, speaker_count: int | None = None) -> Dict[str, Any]:
        """
        识别音频文件

        Args:
            audio_path: 音频文件路径或 16 kHz 单声道采样
            speaker_count: 已知说话人数，省略时由模型估计

        Returns:
            dict: 包含识别结果的字典
        """
        if self.model is None:
            raise RuntimeError("ASR model not loaded")
        if speaker_count is not None and (not self.diarization or not 1 <= speaker_count <= 15):
            raise ValueError("speaker_count requires diarization and must be between 1 and 15")

        res = self.model.generate(
            input=audio_path,
            batch_size_s=300,
            output_timestamp=True,
            sentence_timestamp=True,
            preset_spk_num=speaker_count,
        )
        result = self._parse_result(res)
        if speaker_count is not None:
            labels = {sentence["spk"] for sentence in result["sentences"] if "spk" in sentence}
            observed = len(labels)
            result["diarization"] = {
                "requested_speakers": speaker_count,
                "observed_speakers": observed,
                "status": "matched" if observed == speaker_count else "count_mismatch",
            }
        return result

    def _parse_result(self, res: Any) -> Dict[str, Any]:
        """解析 FunASR 返回结果"""
        item = res[0] if isinstance(res, list) and res else res
        if not isinstance(item, dict):
            return {"text": "", "sentences": []}

        text_parts = []

        # 合并文本，并清理不需要的字段
        cleaned_sentences = []
        for s in item.get("sentence_info") or []:
            txt = s.get("text", "")
            if txt:
                text_parts.append(txt)
            sentence = {
                "text": txt,
                "start": s.get("start", 0),
                "end": s.get("end", 0),
            }
            if "spk" in s:
                sentence["spk"] = s["spk"]
            cleaned_sentences.append(sentence)

        full_text = "".join(text_parts) or item.get("text") or ""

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
