"""Optional SFT warm start on rejection-sampled traces (src/rft.py): the model's own correct outputs on train.

Loss is on the completion only; each trace ends with <|im_end|>, so the model learns to stop after the
FINAL line exactly as it does at inference.

    python -m src.sft --data runs/rft_decomp/data.jsonl --lora all_r1 --out runs/sft_decomp_all_r1
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import get_peft_model
from trl import SFTConfig, SFTTrainer

from .data import load_rows
from .lora import check_budget, lora_config
from .modeling import load_model, load_tokenizer, precision, read_run_config
from .prompts import render
from .trainlog import JsonlLogger, gpu_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="data.jsonl file(s) from src.rft")
    ap.add_argument("--prompt", default=None, help="defaults to the prompt the traces were sampled with")
    ap.add_argument("--lora", default="all_r1")
    ap.add_argument("--init-adapter", default=None, help="continue training this adapter instead of a new one")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--split", default="train_fit",
                    help="keep traces of these questions only: train_fit (dev held out, ablations) or train (final)")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt or json.loads((Path(args.data[0]).parent / "stats.json").read_text())["prompt"]
    tok = load_tokenizer()
    eos = "<|im_end|>"
    allowed = {r["id"] for r in load_rows(args.split)}
    assert all(i.startswith("train_") for i in allowed), "SFT may only use train questions"
    examples = []
    for path in args.data:
        for line in open(path):
            x = json.loads(line)
            if x["id"] in allowed:
                # "prefix" (make_traces.py --aug retry): the start of a trace, up to a slipped value, as part of the
                # prompt, so the loss covers only the ` redo` and the rest
                examples.append({"prompt": render(tok, x["expression"], prompt) + x.get("prefix", ""),
                                 "completion": x["completion"] + eos})
    ds = Dataset.from_list(examples).shuffle(seed=args.seed)

    prec = precision(args.precision)
    model = load_model(args.init_adapter, dtype="bfloat16" if prec == "bf16" else "float32", trainable=True, tok=tok)
    if not args.init_adapter:
        model = get_peft_model(model, lora_config(args.lora))
    lora_name = read_run_config(args.init_adapter).get("lora", args.lora) if args.init_adapter else args.lora
    n_trainable = check_budget(model)
    print(f"trainable parameters: {n_trainable:,} ({lora_name}); examples: {len(ds)}; prompt: {prompt}")

    cfg = SFTConfig(
        output_dir=str(out), learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_steps=0.05, logging_steps=5, save_strategy="no",
        completion_only_loss=True, max_length=1024, bf16=prec == "bf16", fp16=prec == "fp16", report_to="none", seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.add_callback(JsonlLogger(out / "log.jsonl"))
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    trainer.model.save_pretrained(out / "adapter")
    run_config = {
        "stage": "sft", "prompt": prompt, "lora": lora_name, "trainable_params": n_trainable,
        "init_adapter": args.init_adapter, "data": args.data, "n_examples": len(ds), "args": vars(args),
        "gpu": gpu_name(), "host": platform.node(), "precision": prec, "train_seconds": round(seconds, 1),
    }
    (out / "adapter" / "run_config.json").write_text(json.dumps(run_config, indent=1))
    (out / "run_config.json").write_text(json.dumps(run_config, indent=1))
    print(json.dumps(run_config, indent=1))


if __name__ == "__main__":
    main()
