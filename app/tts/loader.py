"""Local inference loader for the pinned CosyVoice2-0.5B configuration."""

import hashlib

import torch
from cosyvoice.cli.cosyvoice import CosyVoice2
from cosyvoice.cli.frontend import CosyVoiceFrontEnd
from cosyvoice.cli.model import CosyVoice2Model
from cosyvoice.llm.llm import Qwen2Encoder
from hyperpyyaml import load_hyperpyyaml
from transformers import AutoModelForCausalLM, Qwen2Config
from transformers.modeling_utils import no_init_weights

from app.telemetry import measure_stage

_STOCK_CONFIG_SHA256 = "0af2c0d010c477187c39f3e8fd5f1ae2e4e6f90ad03ba37c10ed6c6a87b05959"


class CheckpointEncoder(Qwen2Encoder):
    def __init__(self, pretrain_path):
        torch.nn.Module.__init__(self)
        config = Qwen2Config.from_pretrained(pretrain_path, local_files_only=True)
        # The strict llm.pt load below supplies every parameter. Construct
        # ordinary CPU buffers (including rotary frequencies) as usual.
        with no_init_weights():
            self.model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.get_default_dtype())
        self.model.tie_weights()


class _LocalCosyVoice2(CosyVoice2):
    def __init__(self, directory, config):
        self.model_dir = str(directory)
        self.fp16 = torch.cuda.is_available()
        config = config.replace("!new:cosyvoice.llm.llm.Qwen2Encoder", "!new:app.tts.loader.CheckpointEncoder")
        with measure_stage("tts_model_config"):
            parts = load_hyperpyyaml(config, {
                "qwen_pretrain_path": str(directory / "CosyVoice-BlankEN"),
                "hifigan": None,  # Training-only discriminator.
            })
        self.sample_rate = parts["sample_rate"]
        with measure_stage("tts_frontend_load"):
            self.frontend = CosyVoiceFrontEnd(
                parts["get_tokenizer"], parts["feat_extractor"], str(directory / "campplus.onnx"),
                str(directory / "speech_tokenizer_v2.onnx"), str(directory / "spk2info.pt"), parts["allowed_special"],
            )
        self.model = CosyVoice2Model(parts["llm"], parts["flow"], parts["hift"], self.fp16)
        del parts
        with measure_stage("tts_checkpoint_load"):
            self.model.load(str(directory / "llm.pt"), str(directory / "flow.pt"), str(directory / "hift.pt"))


def load_model(directory):
    cuda = torch.cuda.is_available()
    if cuda:
        config = (directory / "cosyvoice2.yaml").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(config).hexdigest() == _STOCK_CONFIG_SHA256:
            return _LocalCosyVoice2(directory, config.decode("utf-8"))
    return CosyVoice2(str(directory), fp16=cuda)
