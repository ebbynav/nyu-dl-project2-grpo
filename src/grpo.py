"""GRPO training of a LoRA adapter on Qwen2.5-0.5B-Instruct (TRL GRPOTrainer), optionally starting from an SFT adapter.

    # supplied-starter baseline, re-implemented from the competition description
    python -m src.grpo --prompt basic --lora qv_r8 --reward starter --num-generations 4 \
        --max-completion-length 64 --beta 0.04 --loss-type grpo --out runs/grpo_starter
    # our recipe, from the SFT warm start
    python -m src.grpo --init-adapter runs/sft_x/adapter --reward partial --num-generations 8 --out runs/grpo_x

Each optimizer step generates `--prompts-per-step` x `--num-generations` completions (one generation round per
step, so training stays on-policy) and trains on them in micro-batches of `--micro-batch` completions.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from .data import load_rows
from .lora import check_budget, lora_config
from .modeling import gpu_memory_gb, load_model, load_tokenizer, precision, read_run_config
from .prompts import render
from .rewards import get_reward_funcs
from .trainlog import JsonlLogger, gpu_name


def oversampled(rows: list[dict], spec: str | None) -> list[dict]:
    """spec like 'NN*NN-NN=3,NN*N=2' repeats those templates' questions (curriculum reweighting). Spaces in template
    names are optional, so the spec survives shell word splitting."""
    if not spec:
        return rows
    key = lambda t: t.replace(" ", "")
    factors = {key(k): int(v) for k, v in (part.rsplit("=", 1) for part in spec.split(","))}
    unknown = set(factors) - {key(r["template"]) for r in rows}
    assert not unknown, f"unknown templates in --oversample: {unknown}"
    return [r for r in rows for _ in range(factors.get(key(r["template"]), 1))]


def focused(rows: list[dict], samples: str | None, factor: int, threshold: float = 1.0) -> list[dict]:
    """Repeat questions the model still misses: those whose pass rate in SAMPLES (src.rft samples.jsonl of the
    current model on train) is below `threshold` appear `factor` times (training-data reweighting)."""
    if not samples:
        return rows
    hits, n = {}, {}
    for line in open(samples):
        s = json.loads(line)
        hits[s["id"]] = hits.get(s["id"], 0) + s["correct"]
        n[s["id"]] = n.get(s["id"], 0) + 1
    weak = {i for i in n if hits[i] / n[i] < threshold}
    out = [r for r in rows for _ in range(factor if r["id"] in weak else 1)]
    print(f"focus: {sum(r['id'] in weak for r in rows)} of {len(rows)} questions below pass rate {threshold}, x{factor}"
          f" -> {len(out)} rows")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=None, help="defaults to the init adapter's prompt")
    ap.add_argument("--lora", default="all_r1", help="preset for a new adapter (ignored with --init-adapter)")
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--split", default="train_fit", help="train_fit (dev held out) or train (final runs)")
    ap.add_argument("--oversample", default=None)
    ap.add_argument("--focus", default=None, help="src.rft samples.jsonl; repeat questions with pass rate < 1")
    ap.add_argument("--focus-factor", type=int, default=4)
    ap.add_argument("--reward", default="partial", choices=["starter", "partial", "trace"],
                    help="trace is GATED until the TA approves it; it needs --reference")
    ap.add_argument("--reference", default=None, help="scripts/make_traces.py data.jsonl, for --reward trace")
    ap.add_argument("--partial-weight", type=float, default=0.3)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="completions per forward/backward; 0 = 64 on GPUs with 40 GB or more, else 16 (same math)")
    ap.add_argument("--max-completion-length", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--loss-type", default="dr_grpo")
    ap.add_argument("--scale-rewards", default="none", help="group | batch | none")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-scheduler", default="constant_with_warmup", help="any transformers scheduler, e.g. cosine")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--vllm-mem", type=float, default=0.3)
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    init_cfg = read_run_config(args.init_adapter)
    prompt = args.prompt or init_cfg.get("prompt")
    assert prompt, "pass --prompt (or --init-adapter with a run_config.json)"
    if init_cfg.get("prompt") and prompt != init_cfg["prompt"]:
        print(f"WARNING: init adapter used prompt '{init_cfg['prompt']}', GRPO uses '{prompt}'")

    tok = load_tokenizer()
    rows = focused(oversampled(load_rows(args.split), args.oversample), args.focus, args.focus_factor)
    extra = lambda r: {}
    if args.reward == "trace":
        assert args.reference, "--reward trace needs --reference (scripts/make_traces.py data.jsonl)"
        refs = {x["id"]: x["completion"] for x in map(json.loads, open(args.reference))}
        assert all(r["id"] in refs for r in rows), "every GRPO question needs a reference trace"
        extra = lambda r: {"reference": refs[r["id"]]}
    ds = Dataset.from_list([{"prompt": render(tok, r["expression"], prompt), "answer": r["answer"],
                             "template": r["template"], **extra(r)} for r in rows]).shuffle(seed=args.seed)

    prec = precision(args.precision)
    model = load_model(args.init_adapter, dtype="bfloat16" if prec == "bf16" else "float32", trainable=True, tok=tok)
    peft_config = None if args.init_adapter else lora_config(args.lora)
    lora_name = init_cfg.get("lora", args.lora) if args.init_adapter else args.lora

    completions_per_step = args.prompts_per_step * args.num_generations
    micro = min(args.micro_batch or (64 if gpu_memory_gb() >= 39 else 16), completions_per_step)
    assert completions_per_step % micro == 0 and micro % args.num_generations == 0
    reward_funcs, reward_weights = get_reward_funcs(args.reward, args.partial_weight)
    scale = {"group": "group", "batch": "batch", "none": "none"}[args.scale_rewards]
    cfg = GRPOConfig(
        output_dir=str(out), learning_rate=args.lr, lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_ratio, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=micro, gradient_accumulation_steps=completions_per_step // micro,
        num_generations=args.num_generations, max_completion_length=args.max_completion_length,
        temperature=args.temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
        beta=args.beta, loss_type=args.loss_type, scale_rewards=scale, reward_weights=reward_weights,
        use_vllm=args.use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_mem,
        bf16=prec == "bf16", fp16=prec == "fp16", logging_steps=1, save_strategy="steps", save_steps=args.save_steps, save_only_model=True,
        report_to="none", seed=args.seed, remove_unused_columns=False,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=reward_funcs, args=cfg, train_dataset=ds,
                          processing_class=tok, peft_config=peft_config)
    n_trainable = check_budget(trainer.model)
    run_config = {
        "stage": "grpo", "prompt": prompt, "lora": lora_name, "trainable_params": n_trainable,
        "init_adapter": args.init_adapter, "n_train_rows": len(ds), "args": vars(args), "gpu": gpu_name(),
        "host": platform.node(), "precision": prec, "micro_batch": micro, "train_seconds": None,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=1))  # checkpoints are evaluable mid-run
    print(f"trainable parameters: {n_trainable:,} ({lora_name}); rows: {len(ds)}; prompt: {prompt}; gpu: {gpu_name()}")

    trainer.add_callback(JsonlLogger(out / "log.jsonl"))
    t0 = time.time()
    trainer.train()
    run_config["train_seconds"] = round(time.time() - t0, 1)
    trainer.model.save_pretrained(out / "adapter")
    (out / "adapter" / "run_config.json").write_text(json.dumps(run_config, indent=1))
    (out / "run_config.json").write_text(json.dumps(run_config, indent=1))
    print(json.dumps(run_config, indent=1))


if __name__ == "__main__":
    main()
