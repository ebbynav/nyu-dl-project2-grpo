"""Sampling several completions per prompt: vLLM on CUDA (fast), Hugging Face generate elsewhere.
Used only to build training data (rejection sampling) and pass@k statistics, never for submissions."""
from __future__ import annotations

import torch
from transformers import GenerationConfig

from .modeling import BASE_MODEL, load_model, load_tokenizer, stop_token_ids


def _vllm_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import vllm  # noqa: F401
    except ImportError:
        return False
    return True


def sample(prompts: list[str], n: int, temperature: float, max_new_tokens: int = 128, adapter: str | None = None,
           engine: str = "auto", dtype: str = "bfloat16", batch_size: int = 16, seed: int = 0):
    """Returns (list over prompts of lists of {completion, n_tokens, finished}, engine used)."""
    if engine == "auto":
        engine = "vllm" if _vllm_available() else "hf"
    if engine == "vllm":
        return _sample_vllm(prompts, n, temperature, max_new_tokens, adapter, dtype, seed), "vllm"
    return _sample_hf(prompts, n, temperature, max_new_tokens, adapter, dtype, batch_size, seed), "hf"


def _sample_vllm(prompts, n, temperature, max_new_tokens, adapter, dtype, seed):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = load_tokenizer()
    if dtype == "bfloat16" and torch.cuda.get_device_capability()[0] < 8:
        dtype = "float16"  # T4 and older have no native bfloat16
    llm = LLM(model=BASE_MODEL, dtype=dtype, seed=seed, enable_lora=adapter is not None, max_lora_rank=8,
              gpu_memory_utilization=0.85, max_model_len=1024, generation_config="vllm")
    params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                            max_tokens=max_new_tokens, stop_token_ids=stop_token_ids(tok), seed=seed)
    lora = LoRARequest("adapter", 1, adapter) if adapter else None
    results = llm.generate(prompts, params, lora_request=lora)
    return [[{"completion": o.text, "n_tokens": len(o.token_ids),
              "finished": o.finish_reason == "stop"} for o in res.outputs] for res in results]


@torch.no_grad()
def _sample_hf(prompts, n, temperature, max_new_tokens, adapter, dtype, batch_size, seed):
    tok = load_tokenizer()
    if dtype == "bfloat16" and not torch.cuda.is_available():
        dtype = "float32"
    model = load_model(adapter, dtype=dtype, tok=tok)
    stops = set(stop_token_ids(tok))
    config = GenerationConfig(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
                              max_new_tokens=max_new_tokens, num_return_sequences=n,
                              eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id)
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        gen = model.generate(**enc, generation_config=config)
        rows = gen[:, enc["input_ids"].shape[1] :].tolist()
        for j in range(0, len(rows), n):
            group = []
            for row in rows[j : j + n]:
                cut = next((k for k, t in enumerate(row) if t in stops), None)
                ids = row if cut is None else row[:cut]
                group.append({"completion": tok.decode(ids, skip_special_tokens=True),
                              "n_tokens": len(ids) + (0 if cut is None else 1), "finished": cut is not None})
            out.append(group)
        print(f"  sampled {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return out
