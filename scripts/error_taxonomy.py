"""Step-level error analysis of model completions on LABELED questions only (train, dev, folds, validation).

Each completion line such as `38 * 47 = 38 * 40 + 38 * 7 = 1520 + 266 = 1786` is a chain of equal-signs. Every link
`lhs = rhs` is one step; the step is wrong when the two sides differ in value. Steps are grouped by kind:
    eval NNNN-NN   an operation evaluated to a number (digit counts shown as N), split by carries/borrows
    rewrite ...    a decomposition such as NN*NN -> NN*NN+NN*N
For every kind it reports how often the step occurs and how often it is wrong, and for every wrong completion the
first wrong step. Completions whose steps are all right but whose answer is wrong are `structure` (a value copied
wrongly between lines, or the order of operations broken) or `final-copy` (FINAL differs from the last value).

This is analysis of the model's own outputs on questions with reference answers. It refuses any row without one,
so it never touches test questions.

usage: python scripts/error_taxonomy.py FILE.jsonl [FILE.jsonl ...] [--top 25]
  FILE: infer completions.jsonl (has expression/answer) or rft samples.jsonl (joined to train by id)
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import operator
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_split  # noqa: E402

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def value(expr: str):
    """Integer value of an expression of integers, + - * and parentheses; None for anything else."""
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None

    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = go(n.left), go(n.right)
            return None if a is None or b is None else OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            a = go(n.operand)
            return None if a is None else -a
        return None

    return go(node)


def shape(expr: str) -> str:
    return re.sub(r"\d+", lambda m: "N" * len(m.group()), expr.replace(" ", ""))


def carries(a: int, b: int, op: str) -> int:
    """Number of digit positions with a carry (a + b) or a borrow (a - b)."""
    n, c = 0, 0
    while a or b:
        da, db = a % 10, b % 10
        if op == "+":
            c = 1 if da + db + c >= 10 else 0
        else:
            c = 1 if da - db - c < 0 else 0
        n += c
        a, b = a // 10, b // 10
    return n


def kind(lhs: str, rhs: str) -> str:
    if re.fullmatch(r"\s*-?\d+\s*", rhs):
        k = "eval " + shape(lhs)
        m = re.fullmatch(r"\s*(\d+)\s*([+-])\s*(\d+)\s*", lhs)
        if m:
            k += f" ({carries(int(m.group(1)), int(m.group(3)), m.group(2))} {'carry' if m.group(2) == '+' else 'borrow'})"
        return k
    return f"rewrite {shape(lhs)} -> {shape(rhs)}"


def analyse(completion: str, answer: int):
    lines = [l.strip() for l in completion.strip().split("\n") if l.strip()]
    if not lines or not re.fullmatch(r"FINAL:\s*-?\d+", lines[-1]):
        return [], "format"
    final = int(lines[-1].split(":")[1])
    steps, last = [], None
    for line in lines[:-1]:
        segs = [s for s in line.split("=")]
        vals = [value(s) for s in segs]
        if any(v is None for v in vals):
            return steps, "unparseable step"
        for i in range(len(segs) - 1):
            steps.append((kind(segs[i], segs[i + 1]), vals[i] == vals[i + 1], f"{segs[i].strip()} = {segs[i + 1].strip()}"))
        last = vals[-1]
    first_bad = next((s for s in steps if not s[1]), None)
    if final == answer:
        return steps, None
    if first_bad:
        return steps, first_bad[0]
    return steps, "final-copy" if last is not None and final != last else "structure"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--examples", type=int, default=2)
    args = ap.parse_args()
    train = {r["id"]: r for r in load_split("train")}
    step_total, step_bad = collections.Counter(), collections.Counter()
    first, first_by_t, n_by_t, wrong_by_t, ex = (collections.Counter(), collections.defaultdict(collections.Counter),
                                                 collections.Counter(), collections.Counter(), collections.defaultdict(list))
    for f in args.files:
        for line in open(f):
            r = json.loads(line)
            if "answer" not in r or r.get("answer") is None:
                base = train.get(r["id"])
                assert base is not None, f"{f}: row {r['id']} has no reference answer; test rows are never analysed"
                r = {**base, **r, "answer": base["answer"]}
            assert r["answer"] is not None and not str(r["id"]).startswith("test"), "labelled rows only"
            steps, err = analyse(r["completion"], r["answer"])
            t = r["template"]
            n_by_t[t] += 1
            for k, ok, _ in steps:
                step_total[k] += 1
                step_bad[k] += not ok
            if err:
                wrong_by_t[t] += 1
                first[err] += 1
                first_by_t[t][err] += 1
                bad = next((s for s in steps if not s[1]), None)
                if len(ex[err]) < args.examples:
                    ex[err].append(f"{r['expression']} = {r['answer']}: " + (bad[2] if bad else r["completion"].replace("\n", " | ")))
    total = sum(n_by_t.values())
    print(f"{total} completions, {sum(wrong_by_t.values())} wrong ({sum(wrong_by_t.values()) / total:.2%})")
    for t in sorted(n_by_t):
        print(f"  {t:15s} {wrong_by_t[t]:5d}/{n_by_t[t]:<5d} wrong ({wrong_by_t[t] / n_by_t[t]:.2%})  first errors: "
              + ", ".join(f"{k} x{v}" for k, v in first_by_t[t].most_common(4)))
    print("\nfirst wrong step (all templates):")
    for k, v in first.most_common(args.top):
        print(f"  {v:5d}  {k:45s} e.g. {' || '.join(ex[k])[:150]}")
    print("\nstep error rate (steps seen >= 20 times, worst first):")
    rates = sorted(((step_bad[k] / step_total[k], k) for k in step_total if step_total[k] >= 20), reverse=True)
    for rate, k in rates[: args.top]:
        print(f"  {rate:7.2%}  {step_bad[k]:5d}/{step_total[k]:<6d} {k}")


if __name__ == "__main__":
    main()
