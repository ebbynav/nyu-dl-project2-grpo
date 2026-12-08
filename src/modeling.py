"""Loading the frozen base model (optionally with a LoRA adapter) and the tokenizer."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def precision(requested: str = "auto") -> str:
    """Training precision: bf16 on GPUs with native bfloat16 (compute capability 8+: A100, L4, ...), fp16 autocast
    over float32 weights on older CUDA GPUs (Kaggle's T4), fp32 elsewhere (Mac)."""
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "fp32"
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


def gpu_memory_gb() -> float:
    return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def stop_token_ids(tok) -> list[int]:
    """<|im_end|> ends an assistant turn; <|endoftext|> is the base EOS. Generation stops at either."""
    return sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")})


def greedy_config(tok, max_new_tokens: int = 128) -> GenerationConfig:
    """Plain greedy decoding. Qwen's default generation_config samples (T=0.7, top_p=0.8, top_k=20) and adds a
    repetition penalty of 1.1, which would also change greedy outputs, so none of it is inherited."""
    return GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
        temperature=None, top_p=None, top_k=None,
        eos_token_id=stop_token_ids(tok), pad_token_id=tok.pad_token_id,
    )


def neutralize_generation_config(model, tok) -> None:
    """Replace the Hub generation_config (sampling T=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1).
    transformers fills any unset generation value from it, so without this those settings would leak into
    training-time sampling and could change decoding. Only the special token ids are kept."""
    model.generation_config = GenerationConfig(
        bos_token_id=tok.convert_tokens_to_ids("<|endoftext|>"),
        eos_token_id=stop_token_ids(tok),
        pad_token_id=tok.pad_token_id,
    )


def load_model(adapter: str | None = None, dtype: str = "float32", device: str = "auto", trainable: bool = False,
               tok=None):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=DTYPES[dtype])
    neutralize_generation_config(model, tok or load_tokenizer())
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    model.to(pick_device(device))
    if not trainable:
        model.eval()
    return model


def read_run_config(adapter: str | None) -> dict:
    """run_config.json saved next to an adapter (prompt name, LoRA preset, training args)."""
    if not adapter:
        return {}
    for path in (Path(adapter) / "run_config.json", Path(adapter).parent / "run_config.json"):
        if path.exists():
            return json.loads(path.read_text())
    return {}
