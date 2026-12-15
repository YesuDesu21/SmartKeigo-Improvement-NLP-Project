"""Single-sentence inference for the fine-tuned T5 baseline (Track B), used by the Streamlit app.

Environment variables (all optional; with none set, the local checkpoint is loaded at full precision):
    T5_MODEL_ID   Hugging Face repo id to load instead of the local checkpoint
    HF_TOKEN      token for a private T5_MODEL_ID repo
    T5_QUANTIZE   "1" = int8 Linear layers (less memory, CPU only), "0" = full precision.
                  Defaults to "1" when T5_MODEL_ID is set, "0" otherwise.
"""
import gc
import os
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from training.train_t5 import fmt

DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "t5-keigo" / "best"
T5_REGISTERS = ("teineigo", "sonkeigo", "kenjogo", "no_change")


class T5Keigo:
    def __init__(self, ckpt: str | Path | None = None, quantize: bool | None = None):
        model_id = os.environ.get("T5_MODEL_ID", "").strip()
        source = str(ckpt or model_id or DEFAULT_CKPT)
        if quantize is None:
            quantize = (os.environ.get("T5_QUANTIZE", "").strip() or ("1" if model_id else "0")) == "1"
        token = os.environ.get("HF_TOKEN", "").strip() or None

        self.tok = T5Tokenizer.from_pretrained(source, is_fast=False, token=token)
        self.model = T5ForConditionalGeneration.from_pretrained(source, low_cpu_mem_usage=True, token=token).eval()
        if quantize:
            # Per-channel int8, with lm_head left in float: the default per-tensor int8 badly hurts the output
            # (test split BLEU 67 vs 83 in full precision; this setup gives the full-precision output on 93 of
            # 97 sentences). lm_head shares its weights with the embedding, so keeping it costs no memory.
            # inplace: the default deep-copies the full-precision model first, doubling the peak.
            lm_head, self.model.lm_head = self.model.lm_head, torch.nn.Identity()
            torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear: torch.quantization.per_channel_dynamic_qconfig}, inplace=True)
            self.model.lm_head = lm_head
            gc.collect()

    def formalize(self, text: str, register: str) -> str:
        """Same decoding settings as predict_t5.py (beam 4, max 128)."""
        ids = self.tok(fmt(register, text), return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = self.model.generate(**ids, num_beams=4, max_length=128)
        return self.tok.decode(out[0], skip_special_tokens=True)
