"""Near-miss analysis: how close a model is to an error, on LABELED held-out questions (folds, dev, validation).

Greedy accuracy on 300-360 questions moves by 1-2 between good models, which is noise. This measures every token
instead. The scripted reference trace of each question (scripts/make_traces.py, from its label) is fed to the model
teacher-forced, and at each completion token we record the probability of the reference token and whether it is the
model's top choice. Greedy decoding reproduces the reference trace exactly when, and only when, every reference token
is the top choice, so
    flip      a token where another token is preferred: the greedy answer goes wrong there (an actual error)
    p < 0.9   a near-miss: right, but a small change to the weights could flip it
    NLL       total negative log-likelihood of the reference completions
Near-misses are ~10-50x more frequent than errors, so two models can be told apart on the same 660 questions.
Each near-miss is also attributed to its step (the text of its line up to the token), to show which kinds of step are
fragile.

Only rows with a reference answer are used; test rows are refused, so no test answer is ever computed.

usage: python scripts/margins.py --adapter DIR [--adapter DIR ...] --split fold0 [--split validation] [--style chunk3]
writes DIR/margins_<split>.json for every adapter and prints a comparison table
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_traces import STYLES  # noqa: E402
from src.data import load_rows  # noqa: E402
from src.modeling import load_model, load_tokenizer, read_run_config  # noqa: E402
from src.prompts import render  # noqa: E402

THRESHOLDS = (0.5, 0.9, 0.99)
# Sampling temperatures for the GRPO signal estimate: P_T = probability of sampling the whole reference trace at T.
# A GRPO group of G samples learns only when its rewards differ, with probability 1 - P^G - (1 - P)^G.
TEMPS = (1.0, 1.5, 2.0, 3.0)
GROUP = 8


def step_kind(line_prefix: str) -> str:
    """Kind of the step a token belongs to, from the text of its line up to that token (digits shown as N)."""
    s = re.sub(r"\d", "N", line_prefix.strip())
    if s.startswith("FINAL"):
        return "FINAL"
    if ":" in s:  # chunked add/sub: `NNNN + NNN: NN + NN = NNN, NN + N + N = NN`
        head, _, rest = s.partition(":")
        part = "low" if "," not in rest else "high"
        return f"chunk {'+' if '+' in head else '-'} {part}"
    if s.count("=") >= 2 or ("=" in s and "+" in s.split("=", 1)[1]):
        return "mul1 expanded"
    return "op " + re.sub(r"\s", "", s.split("=")[0])[:12]


@torch.no_grad()
def analyse(model, tok, rows, prompt, style, batch_size=8):
    device = next(model.parameters()).device
    eos = "<|im_end|>"
    per_q = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        seqs, spans = [], []
        for r in batch:
            completion, ans = STYLES[style](r["expression"])
            assert ans == int(r["answer"]), f"{r['id']}: reference trace gives {ans}, label {r['answer']}"
            p_ids = tok(render(tok, r["expression"], prompt), add_special_tokens=False)["input_ids"]
            c_ids = tok(completion + eos, add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + c_ids)
            spans.append((len(p_ids), len(c_ids), completion))
        # Left padding, so every completion ends at the last position and only the last K + 1 positions need logits
        # (the full 151k-vocabulary logits of whole prompts do not fit in memory). Positions are counted from each
        # row's first real token, as in generation.
        width = max(map(len, seqs))
        k = max(nc for _, nc, _ in spans)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, logits_to_keep=k + 1).logits
        logits = logits[:, :-1].float()  # kept index i predicts position width - k + i
        ids_k = ids[:, width - k:]
        trace_lp = {t: (torch.log_softmax(logits / t, dim=-1).gather(2, ids_k[..., None])[..., 0]) for t in TEMPS}
        logp = torch.log_softmax(logits, dim=-1)
        for b, (r, (np_, nc, completion)) in enumerate(zip(batch, spans)):
            target = ids[b, width - nc:]
            rows_lp = logp[b, k - nc:]
            lp = rows_lp.gather(1, target[:, None])[:, 0]
            top = rows_lp.argmax(-1)
            p = lp.exp().tolist()
            flips = (top != target).tolist()
            text_ids = target.tolist()
            toks = []
            for j, (pj, fj) in enumerate(zip(p, flips)):
                prefix = tok.decode(text_ids[:j])
                line = prefix.split("\n")[-1]
                toks.append({"p": pj, "flip": bool(fj), "kind": step_kind(line + tok.decode([text_ids[j]])),
                             "at": (line + "[" + tok.decode([text_ids[j]]) + "]")[-60:]})
            p_trace = {t: math.exp(float(trace_lp[t][b, k - nc:].sum())) for t in TEMPS}
            per_q.append({"id": r["id"], "template": r["template"], "expression": r["expression"],
                          "nll": -float(lp.sum()), "min_p": min(p), "p_trace": p_trace, "tokens": toks})
    return per_q


def summarize(per_q):
    by_t = collections.defaultdict(lambda: collections.Counter())
    kinds = collections.defaultdict(collections.Counter)
    worst = []
    total = collections.Counter()
    for q in per_q:
        t = by_t[q["template"]]
        t["questions"] += 1
        t["nll"] += q["nll"]
        t["q_flip"] += any(x["flip"] for x in q["tokens"])
        for th in THRESHOLDS:
            t[f"q_p<{th}"] += q["min_p"] < th
        for temp, pt in q["p_trace"].items():
            t[f"T{temp}_expected_correct"] += pt
            t[f"T{temp}_informative_groups"] += 1 - pt ** GROUP - (1 - pt) ** GROUP
        for x in q["tokens"]:
            t["tokens"] += 1
            t["flips"] += x["flip"]
            kinds[x["kind"]]["tokens"] += 1
            kinds[x["kind"]]["flips"] += x["flip"]
            for th in THRESHOLDS:
                t[f"p<{th}"] += x["p"] < th
                kinds[x["kind"]][f"p<{th}"] += x["p"] < th
            if x["p"] < 0.9:
                worst.append((x["p"], q["expression"], x["at"]))
    for t in by_t.values():
        total.update(t)
    worst.sort()
    return {"total": dict(total), "by_template": {k: dict(v) for k, v in sorted(by_t.items())},
            "by_step": {k: dict(v) for k, v in sorted(kinds.items())},
            "worst": [{"p": round(p, 4), "expression": e, "at": a} for p, e, a in worst[:40]],
            "questions": [{"id": q["id"], "min_p": round(q["min_p"], 5),
                           "p_trace": {str(t): round(v, 5) for t, v in q["p_trace"].items()}} for q in per_q]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--split", action="append", required=True, help="labelled splits only (foldK, dev, validation, train_nofoldK, train)")
    ap.add_argument("--style", default=None, choices=sorted(STYLES), help="default: the adapter's prompt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--show", type=int, default=12, help="near-misses to print per adapter and split")
    args = ap.parse_args()
    tok = load_tokenizer()
    table = []
    for adapter in args.adapter:
        prompt = read_run_config(adapter).get("prompt", args.style)
        style = args.style or prompt
        model = load_model(adapter, dtype=args.dtype, tok=tok)
        for split in args.split:
            rows = load_rows(split)
            assert all(r.get("answer") is not None and not r["id"].startswith("test") for r in rows), "labelled rows only"
            s = summarize(analyse(model, tok, rows, prompt, style, args.batch_size))
            s.update(adapter=adapter, split=split, prompt=prompt, style=style)
            (Path(adapter) / f"margins_{split}.json").write_text(json.dumps(s, indent=1))
            t = s["total"]
            table.append((adapter, split, t))
            print(f"\n== {adapter} on {split} ({t['questions']} questions, {t['tokens']} tokens)")
            print(f"   questions with a flip {t['q_flip']}  with p<0.5 {t['q_p<0.5']}  p<0.9 {t['q_p<0.9']}  "
                  f"p<0.99 {t['q_p<0.99']}  |  tokens: flips {t['flips']}  p<0.9 {t['p<0.9']}  p<0.99 {t['p<0.99']}  "
                  f"NLL {t['nll']:.2f}")
            print("   sampling (G=%d): " % GROUP + "  ".join(
                f"T={temp}: correct {t[f'T{temp}_expected_correct']:.1f}, informative groups {t[f'T{temp}_informative_groups']:.1f}"
                for temp in TEMPS))
            for k, v in s["by_step"].items():
                if v.get("p<0.99"):
                    print(f"   {k:18s} tokens {v['tokens']:6d}  flips {v['flips']:3d}  p<0.9 {v['p<0.9']:3d}  "
                          f"p<0.99 {v['p<0.99']:4d}")
            for w in s["worst"][: args.show]:
                print(f"   p={w['p']:.3f}  {w['expression']:16s} {w['at']}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("\nadapter | split | q flip | q p<0.9 | q p<0.99 | tok p<0.9 | tok p<0.99 | NLL")
    for adapter, split, t in table:
        print(f"{adapter} | {split} | {t['q_flip']} | {t['q_p<0.9']} | {t['q_p<0.99']} | {t['p<0.9']} | "
              f"{t['p<0.99']} | {t['nll']:.2f}")


if __name__ == "__main__":
    main()
