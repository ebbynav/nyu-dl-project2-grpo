"""Rejection-sampling data for the SFT warm start: the model's OWN correct traces on train questions.

For each train question we sample n completions (with the fixed prompt) and keep those whose final line
`FINAL: <int>` matches the provided train answer and that stop within 128 tokens. Only the train questions
and answers are used: no new problems, and no traces written by code.

    python -m src.rft --prompt decomp --split train_fit --n 16 --temperature 0.8 --out runs/rft_decomp
    python -m src.rft --adapter runs/grpo_x/adapter --split train_fit --n 16 --out runs/rft2   # round 2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from .data import load_rows
from .modeling import read_run_config
from .parser import parse_strict
from .prompts import render
from .sampling import sample

MAX_NEW_TOKENS = 128


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--split", default="train_fit", help="train_fit (train minus dev) or train")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--keep", type=int, default=4, help="max distinct correct traces kept per question")
    ap.add_argument("--select", default="random", choices=["random", "shortest"])
    ap.add_argument("--engine", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=16, help="questions per HF batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt = args.prompt or read_run_config(args.adapter).get("prompt")
    assert prompt, "pass --prompt or an adapter with run_config.json"
    rows = load_rows(args.split)[: args.limit or None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    from .modeling import load_tokenizer

    tok = load_tokenizer()
    prompts = [render(tok, r["expression"], prompt) for r in rows]
    samples, engine = sample(prompts, n=args.n, temperature=args.temperature, max_new_tokens=MAX_NEW_TOKENS,
                             adapter=args.adapter, engine=args.engine, dtype=args.dtype,
                             batch_size=args.batch_size, seed=args.seed)
    seconds = time.time() - t0

    rng = random.Random(args.seed)
    kept, per_template = [], defaultdict(lambda: {"questions": 0, "samples": 0, "correct": 0, "solved": 0, "kept": 0})
    with open(out / "samples.jsonl", "w") as f_all:
        for r, group in zip(rows, samples):
            stats = per_template[r["template"]]
            stats["questions"] += 1
            correct = []
            for s in group:
                ok = s["finished"] and parse_strict(s["completion"]) == r["answer"]
                stats["samples"] += 1
                stats["correct"] += ok
                f_all.write(json.dumps({"id": r["id"], "template": r["template"], **s, "correct": ok}) + "\n")
                if ok:
                    correct.append(s)
            stats["solved"] += bool(correct)
            distinct = list({s["completion"].strip(): s for s in correct}.values())
            if args.select == "shortest":
                distinct.sort(key=lambda s: s["n_tokens"])
            else:
                rng.shuffle(distinct)
            for s in distinct[: args.keep]:
                kept.append({"id": r["id"], "expression": r["expression"], "template": r["template"],
                             "difficulty": r["difficulty"], "completion": s["completion"].strip(),
                             "n_tokens": s["n_tokens"]})
                stats["kept"] += 1

    with open(out / "data.jsonl", "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")
    report = {
        "prompt": prompt, "adapter": args.adapter, "split": args.split, "n": args.n,
        "temperature": args.temperature, "engine": engine, "seconds": round(seconds, 1), "kept": len(kept),
        "per_template": {t: {**s, "pass@1": round(s["correct"] / s["samples"], 4),
                             f"pass@{args.n}": round(s["solved"] / s["questions"], 4)}
                         for t, s in sorted(per_template.items())},
    }
    (out / "stats.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
