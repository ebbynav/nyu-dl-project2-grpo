"""The exact inference script used for every submission and every reported validation number.

One greedy completion per question, at most 128 new tokens, one fixed prompt template (the one the adapter
was trained with, read from its run_config.json), and the parser in src/parser.py. No sampling, reranking,
ensembling or arithmetic outside the model.

    # submission
    python -m src.infer --adapter final/adapter --split test --out final/submission.csv
    # validation accuracy (overall, per difficulty, per template)
    python -m src.infer --adapter final/adapter --split validation --out runs/X/eval_validation
    # frozen base model
    python -m src.infer --prompt decomp --split validation --out runs/base_decomp/eval_validation
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from .data import load_rows
from .modeling import greedy_config, load_model, load_tokenizer, read_run_config, stop_token_ids
from .parser import parse_answer, parse_lenient, parse_strict
from .prompts import render

MAX_NEW_TOKENS = 128


@torch.no_grad()
def generate_greedy(model, tok, prompts: list[str], batch_size: int = 32, max_new_tokens: int = MAX_NEW_TOKENS):
    """Greedy completions with left padding. Returns dicts: completion, n_tokens, finished (stopped before the cap)."""
    config = greedy_config(tok, max_new_tokens)
    stops = set(stop_token_ids(tok))
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        gen = model.generate(**enc, generation_config=config)
        for row in gen[:, enc["input_ids"].shape[1] :].tolist():
            cut = next((j for j, t in enumerate(row) if t in stops), None)
            ids = row if cut is None else row[:cut]
            out.append({
                "completion": tok.decode(ids, skip_special_tokens=True),
                "n_tokens": len(ids) + (0 if cut is None else 1),
                "finished": cut is not None,
            })
    return out


def score(rows: list[dict], gens: list[dict]) -> list[dict]:
    records = []
    for r, g in zip(rows, gens):
        strict, lenient = parse_strict(g["completion"]), parse_lenient(g["completion"])
        pred = parse_answer(g["completion"])
        records.append({
            "id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"], "template": r["template"],
            **g, "pred": pred, "strict_ok": strict is not None, "parsers_agree": strict == lenient,
            "answer": r["answer"], "correct": (r["answer"] is not None and pred == r["answer"]),
        })
    return records


def summarize(records: list[dict]) -> dict:
    def acc(sub):
        return round(sum(x["correct"] for x in sub) / len(sub), 4) if sub else None

    n = len(records)
    summary = {
        "n": n,
        "accuracy": acc(records),
        "correct": sum(x["correct"] for x in records),
        "by_difficulty": {d: acc([x for x in records if x["difficulty"] == d]) for d in ("easy", "medium", "hard")},
        "by_template": {},
        "strict_format_rate": round(sum(x["strict_ok"] for x in records) / n, 4),
        "parser_disagreements": sum(not x["parsers_agree"] for x in records),
        "truncated": sum(not x["finished"] for x in records),
        "no_answer": sum(x["pred"] is None for x in records),
        "mean_tokens": round(sum(x["n_tokens"] for x in records) / n, 1),
        "max_tokens": max(x["n_tokens"] for x in records),
    }
    for t in sorted({x["template"] for x in records}):
        summary["by_template"][t] = acc([x for x in records if x["template"] == t])
    return summary


def print_summary(summary: dict, title: str = "") -> None:
    if title:
        print(f"== {title}")
    if summary["accuracy"] is not None:
        print(f"accuracy {summary['accuracy']:.4f} ({summary['correct']}/{summary['n']})  "
              + "  ".join(f"{d} {v:.3f}" for d, v in summary["by_difficulty"].items() if v is not None))
        print("  " + "  ".join(f"[{t}] {v:.3f}" for t, v in summary["by_template"].items()))
    print(f"  strict format {summary['strict_format_rate']:.3f}  parser disagreements {summary['parser_disagreements']}  "
          f"truncated {summary['truncated']}  no answer {summary['no_answer']}  "
          f"tokens mean {summary['mean_tokens']} max {summary['max_tokens']}")


def run(adapter: str | None, prompt: str | None, split: str, batch_size: int = 32, dtype: str = "float32",
        device: str = "auto", limit: int | None = None, dev_per_template: int = 50):
    cfg = read_run_config(adapter)
    prompt = prompt or cfg.get("prompt")
    assert prompt, "no prompt: pass --prompt, or an adapter whose run_config.json names one"
    if adapter and cfg.get("prompt") and prompt != cfg["prompt"]:
        print(f"WARNING: adapter was trained with prompt '{cfg['prompt']}', evaluating with '{prompt}'")
    rows = load_rows(split, dev_per_template=dev_per_template)[: limit or None]
    tok = load_tokenizer()
    model = load_model(adapter, dtype=dtype, device=device, tok=tok)
    t0 = time.time()
    gens = generate_greedy(model, tok, [render(tok, r["expression"], prompt) for r in rows], batch_size)
    records = score(rows, gens)
    meta = {"adapter": adapter, "prompt": prompt, "split": split, "dtype": dtype, "device": str(model.device),
            "batch_size": batch_size, "seconds": round(time.time() - t0, 1)}
    return records, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for the frozen base model)")
    ap.add_argument("--prompt", default=None, help="prompt name; defaults to the adapter's training prompt")
    ap.add_argument("--split", default="validation", help="validation | test | train | dev | train_fit")
    ap.add_argument("--out", required=True, help="a .csv path for test; otherwise an output directory")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    args = ap.parse_args()

    records, meta = run(args.adapter, args.prompt, args.split, args.batch_size, args.dtype, args.device, args.limit)
    out = Path(args.out)
    if args.split == "test":
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for x in records:
                w.writerow([x["id"], x["pred"] if x["pred"] is not None else 0])
        with open(out.with_suffix(".completions.jsonl"), "w") as f:
            for x in records:
                f.write(json.dumps(x) + "\n")
        summary = summarize(records)
        print_summary(summary, f"test predictions -> {out}")
        (out.with_suffix(".meta.json")).write_text(json.dumps({**meta, **summary}, indent=1))
    else:
        out.mkdir(parents=True, exist_ok=True)
        summary = summarize(records)
        print_summary(summary, f"{args.split}: {args.adapter or 'base'} / {meta['prompt']}")
        (out / "summary.json").write_text(json.dumps({**meta, **summary}, indent=1))
        with open(out / "completions.jsonl", "w") as f:
            for x in records:
                f.write(json.dumps(x) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
