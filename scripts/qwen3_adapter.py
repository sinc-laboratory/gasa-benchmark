from __future__ import annotations

import logging
from typing import Any

JUDGE_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"

def _load_waveform(audio_input: Any, sample_rate: int):
    import numpy as np

    if isinstance(audio_input, np.ndarray):
        return audio_input.astype(np.float32, copy=False)

    import librosa

    waveform, _ = librosa.load(str(audio_input), sr=sample_rate)
    return waveform.astype(np.float32, copy=False)

def _move_inputs(inputs, model):
    device = getattr(model, "device", None)
    dtype = getattr(model, "dtype", None)
    if hasattr(inputs, "items"):
        for key, val in list(inputs.items()):
            if hasattr(val, "to"):
                val = val.to(device) if device is not None else val
                if hasattr(val, "is_floating_point") and val.is_floating_point() and dtype is not None:
                    val = val.to(dtype)
            inputs[key] = val
        return inputs
    if hasattr(inputs, "to"):
        return inputs.to(device) if device is not None else inputs
    return inputs

class Qwen3OmniAdapter:
    def __init__(self, model_name: str = JUDGE_MODEL) -> None:
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.sample_rate: int | None = None

    def load(self) -> None:
        import torch
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        load_kwargs: dict[str, Any] = {"dtype": "auto", "device_map": "auto"}
        try:
            import flash_attn
            load_kwargs["attn_implementation"] = "flash_attention_2"
            logging.info("Using flash_attention_2")
        except ImportError:
            logging.info("flash-attn not installed; using default attention")

        logging.info("Loading %s", self.model_name)
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            self.model_name, **load_kwargs
        )
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(self.model_name)
        self.tokenizer = self.processor.tokenizer
        fe = self.processor.feature_extractor
        self.sample_rate = fe.sampling_rate

        for attr in ("do_normalize", "normalize"):
            if getattr(fe, attr, False):
                raise RuntimeError(
                    f"judge feature extractor has {attr}=True; it would "
                    "rescale clip loudness before scoring; stop and review "
                    "(loudness is a tested field)"
                )
        logging.info("feature extractor loudness guard passed "
                     "(do_normalize/normalize absent or False)")

    def last_token_log_probs(self, audio_input: Any, probe_text: str, system_prompt: str):
        import torch

        waveform = _load_waveform(audio_input, self.sample_rate)
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": "<inline>"},
                    {"type": "text", "text": probe_text},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=text,
            audio=[waveform],
            images=None,
            videos=None,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = _move_inputs(inputs, self.model)

        with torch.no_grad():
            if hasattr(self.model, "thinker"):
                outputs = self.model.thinker(**inputs)
            else:
                outputs = self.model(**inputs)
        if not hasattr(outputs, "logits"):
            raise RuntimeError("Model forward did not return .logits")
        logits = outputs.logits[0, -1, :]
        return torch.nn.functional.log_softmax(logits, dim=-1).detach().cpu()
