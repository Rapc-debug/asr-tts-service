#!/usr/bin/env python3
"""
模型下载脚本
在有网络的环境下运行，将模型下载到本地 models/ 目录
"""

from modelscope import snapshot_download

def download_models():
    """下载所有需要的模型"""
    cache_dir = "./models"

    models = [
        # ASR 模型 (Paraformer-large-vad-punc)
        "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        # VAD 模型
        "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        # 标点模型
        "damo/punc_ct-transformer_cn-en-common-vocab471067-large",
        # 说话人识别模型 (备用)
        "damo/speech_campplus_sv_zh-cn_16k-common",
    ]

    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Downloading: {model_name}")
        print(f"{'='*60}")

        try:
            local_dir = snapshot_download(
                model_name,
                cache_dir=cache_dir
            )
            print(f"Downloaded to: {local_dir}")
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n{'='*60}")
    print("All models downloaded to: {cache_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    download_models()
