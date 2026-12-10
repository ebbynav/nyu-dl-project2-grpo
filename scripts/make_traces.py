"""Scripted SFT traces: a worked solution for every train question, written by one fixed procedure.

Team decision (Dec 8): SFT may use traces written by a script for the provided train questions, checked against
their train labels. No new questions are made; Python arithmetic is used only here, to write training data, and at
inference the model works alone (one greedy completion, no tools).

The procedure keeps every step to an operation the model does reliably. scripts/error_taxonomy.py measured the
failures of checkpoint-125: additions and subtractions of 3-4 digit numbers that carry or borrow more than once in
one step (`NNNN - NN` with 3 borrows wrong 20% of the time). Every step here is a one-digit product, a sum of a
round number and a two-digit number, or a two-digit addition/subtraction, which the model already does at ~100%.
Big numbers are added and subtracted in two-digit chunks, the last two digits first, so no step has to foresee a
carry; the next line's header (or FINAL) puts the chunks back together:
    Problem: 57 * 86 - 48
    57 * 8 = 456
    57 * 6 = 342
    4560 + 342: 60 + 42 = 102, 45 + 3 + 1 = 49
    4902 - 48: 102 - 48 = 54, 49 - 1 = 48
    FINAL: 4854
Every hard trace fits in 100 tokens (128 allowed). One-digit products are single steps: checkpoint-125 gets them
wrong 0.06% of the time, and expanding them (`57 * 8 = 400 + 56 = 456`) would push hard traces to ~118 tokens.

usage: python scripts/make_traces.py --style chunk --out runs/traces/chunk [--split train]
writes DIR/data.jsonl (src.rft format, for src.sft) and DIR/stats.json (prompt, token lengths)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_rows  # noqa: E402
from src.prompts import PROMPTS  # noqa: E402

MAX_TOKENS = 128


def mul1(x: int, d: int, expand: bool = False) -> str:
    """x * d for a number x and one digit d. Expanded: tens part plus ones part (`57 * 8 = 400 + 56 = 456`)."""
    t, o = divmod(x, 10)
    if not expand or t == 0 or o == 0 or d <= 1:
        return f"{x} * {d} = {x * d}"
    return f"{x} * {d} = {t * 10 * d} + {o * d} = {x * d}"


def add_chunks_u(x: int, y: int) -> tuple[str, int]:
    """Branch-free x + y: the low sum always has 3 digits and its first digit is always added as the carry:
    `4320 + 378: 20 + 78 = 098, 43 + 3 + 0 = 46`."""
    xh, xl = divmod(x, 100)
    yh, yl = divmod(y, 100)
    low = xl + yl
    k = low // 100
    high = xh + yh + k
    assert high * 100 + low % 100 == x + y
    return f"{x} + {y}: {xl:02d} + {yl:02d} = {low:03d}, {xh} + {yh} + {k} = {high}", x + y


def sub_chunks_u(x: int, c: int) -> tuple[str, int]:
    """Branch-free x - c: always borrow 100 for the low chunk, then add back the first digit of the 3-digit result:
    `2236 - 32: 136 - 32 = 104, 22 - 1 + 1 = 22` and `4902 - 48: 102 - 48 = 054, 49 - 1 + 0 = 48`."""
    assert 10 <= c <= 99 and x >= c
    xh, xl = divmod(x, 100)
    low = 100 + xl - c
    k = low // 100
    high = xh - 1 + k
    assert high * 100 + low % 100 == x - c
    return f"{x} - {c}: 1{xl:02d} - {c} = {low:03d}, {xh} - 1 + {k} = {high}", x - c


def add_chunks(x: int, y: int) -> tuple[str, int]:
    """x + y in base-100 chunks, low chunk first: `4560 + 342: 60 + 42 = 102, 45 + 3 + 1 = 49, so 4902`."""
    xh, xl = divmod(x, 100)
    yh, yl = divmod(y, 100)
    low = xl + yl
    k, low2 = divmod(low, 100)
    high = xh + yh + k
    s = high * 100 + low2
    assert s == x + y
    carry = " + 1" if k else ""
    return f"{x} + {y}: {xl:02d} + {yl:02d} = {low:02d}, {xh} + {yh}{carry} = {high}", s


def sub_chunks(x: int, c: int) -> tuple[str, int]:
    """x - c for a two-digit c, low chunk first, borrowing 100 when needed: `4902 - 48: 102 - 48 = 54, 49 - 1 = 48`."""
    assert 10 <= c <= 99 and x >= c
    xh, xl = divmod(x, 100)
    r = x - c
    if xl >= c:
        return f"{x} - {c}: {xl:02d} - {c} = {xl - c:02d}", r
    return f"{x} - {c}: 1{xl:02d} - {c} = {xl + 100 - c:02d}, {xh} - 1 = {xh - 1}", r


def chunk(expression: str, expand: bool = False, uniform: bool = False) -> tuple[str, int]:
    """Scripted solution of one question in the `chunk` procedure (`chunk2` with uniform=True: no branches, the carry
    or borrow is always written as a digit); returns (completion, answer)."""
    add, sub = (add_chunks_u, sub_chunks_u) if uniform else (add_chunks, sub_chunks)
    e = expression.replace(" ", "")
    if m := re.fullmatch(r"(\d+)\*(\d+)-(\d+)", e):  # NN * NN - NN
        a, b, c = map(int, m.groups())
        b1, b0 = divmod(b, 10)
        lines = [mul1(a, b1, expand)]  # a * (tens digit of b); its value times 10 is a * (b rounded down)
        s = a * b
        if b0:
            lines.append(mul1(a, b0, expand))
            line, s = add(a * b1 * 10, a * b0)
            lines.append(line)
        line, r = sub(s, c)
        lines.append(line)
    elif m := re.fullmatch(r"\((\d+)-(\d+)\)\*(\d+)", e):  # (NN - NN) * N
        a, b, d = map(int, m.groups())
        lines = [f"{a} - {b} = {a - b}", mul1(a - b, d, expand)]
        r = (a - b) * d
    elif m := re.fullmatch(r"(\d+)\+(\d+)\*(\d+)", e):  # NN + N * N
        a, d1, d2 = map(int, m.groups())
        r = a + d1 * d2
        lines = [f"{a} + {d1} * {d2} = {a} + {d1 * d2} = {r}"]
    elif m := re.fullmatch(r"(\d+)\*(\d+)", e):  # NN * N
        a, d = map(int, m.groups())
        lines, r = [mul1(a, d, expand)], a * d
    elif m := re.fullmatch(r"(\d+)([+-])(\d+)", e):  # NN + NN, NN - NN
        a, op, b = m.groups()
        r = int(a) + int(b) if op == "+" else int(a) - int(b)
        lines = [f"{a} {op} {b} = {r}"]
    else:
        raise ValueError(f"no procedure for {expression!r}")
    return "\n".join(lines + [f"FINAL: {r}"]), r


def nospace(completion: str) -> str:
    """Drop the spaces inside the steps (a space before a digit is a token of its own in Qwen's tokenizer: the
    worst NN * NN - NN trace goes from 121 to 96 tokens); the FINAL line keeps its `FINAL: ` form."""
    *steps, final = completion.split("\n")
    return "\n".join([s.replace(" ", "") for s in steps] + [final])


def col_fact(a: int, b: int, k: int | None = None) -> str:
    """The units column of a + b (+ k), always as two digits: `6+4+0=10`. Its first digit is the carry."""
    terms = [a % 10, b % 10] + ([k] if k is not None else [])
    return "+".join(map(str, terms)) + f"={sum(terms):02d}"


def chunk4(expression: str, commute: bool = False) -> tuple[str, int]:
    """chunk3 without spaces, and every sum whose first digit depends on a carry gets the one-digit column that
    decides that carry first (Dec 9 near-miss analysis: the held-out slips were the first digit of `630 + 72 = 702`,
    `56 + 4 + 0 = 60`, `31 + 89 = 120`, i.e. a carry the model had to foresee before writing it):
        78*9=630+72,3+7=10,702          (tens column of 630 + 72, then the product)
        7020+546:20+46=066,70+5+0,0+5+0=05,75   (units column of the high chunk sum)
        31+89,1+9=10,120                (units column of a two-digit sum)
    commute=True (training-data variety only, --aug commute): a * b is split by the digits of a instead of b.
    """
    def mul1c(x: int, d: int) -> str:
        t, o = divmod(x, 10)
        if t == 0 or o == 0 or d <= 1:
            return f"{x}*{d}={x * d}"
        p, q = t * d, o * d  # x * d = 10p + q; the tens column is (units of p) + (tens of q)
        return f"{x}*{d}={p * 10}+{q},{p % 10}+{q // 10}={p % 10 + q // 10:02d},{x * d}"

    def add_big(x: int, y: int) -> str:
        xh, xl = divmod(x, 100)
        yh, yl = divmod(y, 100)
        low = xl + yl
        k = low // 100
        high = xh + yh + k
        assert high * 100 + low % 100 == x + y
        return f"{x}+{y}:{xl:02d}+{yl:02d}={low:03d},{xh}+{yh}+{k},{col_fact(xh, yh, k)},{high}"

    e = expression.replace(" ", "")
    if m := re.fullmatch(r"(\d+)\*(\d+)-(\d+)", e):  # NN * NN - NN
        a, b, c = map(int, m.groups())
        if commute:
            a, b = b, a
        b1, b0 = divmod(b, 10)
        lines = [mul1c(a, b1)]
        s = a * b
        if b0:
            lines += [mul1c(a, b0), add_big(a * b1 * 10, a * b0)]
        line, r = sub_chunks_u(s, c)
        lines.append(line.replace(" ", ""))
    elif m := re.fullmatch(r"\((\d+)-(\d+)\)\*(\d+)", e):  # (NN - NN) * N
        a, b, d = map(int, m.groups())
        lines, r = [f"{a}-{b}={a - b}", mul1c(a - b, d)], (a - b) * d
    elif m := re.fullmatch(r"(\d+)\+(\d+)\*(\d+)", e):  # NN + N * N
        a, d1, d2 = map(int, m.groups())
        p = d1 * d2
        lines, r = [f"{a}+{d1}*{d2}={a}+{p},{col_fact(a, p)},{a + p}"], a + p
    elif m := re.fullmatch(r"(\d+)\*(\d+)", e):  # NN * N
        a, d = map(int, m.groups())
        lines, r = [mul1c(a, d)], a * d
    elif m := re.fullmatch(r"(\d+)\+(\d+)", e):  # NN + NN
        a, b = map(int, m.groups())
        lines, r = [f"{a}+{b},{col_fact(a, b)},{a + b}"], a + b
    elif m := re.fullmatch(r"(\d+)-(\d+)", e):  # NN - NN (no near-misses measured: unchanged)
        a, b = map(int, m.groups())
        lines, r = [f"{a}-{b}={a - b}"], a - b
    else:
        raise ValueError(f"no procedure for {expression!r}")
    return "\n".join(lines + [f"FINAL: {r}"]), r


def carry_pairs(x: int, sign: str, y: int) -> str:
    """Column pairs, ones column first: for each column the carry (or borrow) it passes on, then its digit.
    7650+765 -> 05 11 14 08 (then 8415); 1024-38 -> 16 18 19 00 (then 986)."""
    xs, ys = str(x)[::-1], str(y)[::-1]
    out, c = [], 0
    for i in range(max(len(xs), len(ys))):
        a = int(xs[i]) if i < len(xs) else 0
        b = int(ys[i]) if i < len(ys) else 0
        if sign == "+":
            c, d = divmod(a + b + c, 10)
        else:
            d = a - b - c
            c = int(d < 0)
            d += 10 * c
        out.append(f"{c}{d}")
    assert sign == "+" or c == 0, (x, sign, y)
    digits = "".join(p[1] for p in out)[::-1]
    v = x + y if sign == "+" else x - y
    assert int(("1" if c else "") + digits) == v, (x, sign, y)
    return "".join(out)


def rev(expression: str, pairs: bool = False) -> tuple[str, int]:
    """Sums written ones digit first. Dec 9 night: every held-out miss of the chunk styles was a carry decided at a
    column sum of 9 or 10 while writing digits most-significant first (`630+72=602`, `270+27=397`, `53+6+0=69`,
    `56+4+0=50`, `11+87=108`), the same questions failing across seeds and formats. Written ones digit first, each
    digit needs only its own column and the carry of the column just written (Lee et al. 2023, "Teaching Arithmetic
    to Small Transformers"; Zhang-Li et al. 2024, "Reverse That Number!"). Every sum or difference is written
    reversed after `r`, then as the number, which the next step and FINAL use:
        78*9=630+72=r207=702
        78*7=490+56=r645=546
        7020+546=r6657=7566
        7566-68=r8947=7498
        FINAL: 7498
    A two-digit number times a digit is always its tens part plus its ones part; one-digit products are table facts.

    pairs=True (style revc, Dec 10): each sum or difference is written as column pairs after `c` instead of reversed
    digits after `r` (carry_pairs). The rev finals still wavered where `r` leaves the carry implicit: chained carries
    in the 4-digit sum (`7650+765=r52|48`) and chained borrows in the final difference (`2125-29=r69|02`). With pairs
    the carry into each column is the digit written just before it:
        78*9=630+72=c021007=702
        78*7=490+56=c061405=546
        7020+546=c06060507=7566
        7566-68=c18190407=7498"""
    def op(x: int, sign: str, y: int) -> tuple[str, int]:
        v = x + y if sign == "+" else x - y
        assert v >= 0
        if pairs:
            return f"{x}{sign}{y}=c{carry_pairs(x, sign, y)}={v}", v
        return f"{x}{sign}{y}=r{str(v)[::-1]}={v}", v

    def mul(x: int, d: int) -> tuple[str, int]:
        if x < 10:
            return f"{x}*{d}={x * d}", x * d
        t, o = divmod(x, 10)
        line, v = op(t * 10 * d, "+", o * d)
        assert v == x * d
        return f"{x}*{d}={line}", v

    e = expression.replace(" ", "")
    if m := re.fullmatch(r"(\d+)\*(\d+)-(\d+)", e):  # NN * NN - NN
        a, b, c = map(int, m.groups())
        b1, b0 = divmod(b, 10)
        line, p1 = mul(a, b1)
        lines, s = [line], p1 * 10
        if b0:
            line, p0 = mul(a, b0)
            lines.append(line)
            line, s = op(p1 * 10, "+", p0)
            lines.append(line)
        line, r = op(s, "-", c)
        lines.append(line)
    elif m := re.fullmatch(r"\((\d+)-(\d+)\)\*(\d+)", e):  # (NN - NN) * N
        a, b, d = map(int, m.groups())
        line, x = op(a, "-", b)
        line2, r = mul(x, d)
        lines = [line, line2]
    elif m := re.fullmatch(r"(\d+)\+(\d+)\*(\d+)", e):  # NN + N * N
        a, d1, d2 = map(int, m.groups())
        line, r = op(a, "+", d1 * d2)
        lines = [f"{a}+{d1}*{d2}={line}"]
    elif m := re.fullmatch(r"(\d+)\*(\d+)", e):  # NN * N
        line, r = mul(*map(int, m.groups()))
        lines = [line]
    elif m := re.fullmatch(r"(\d+)([+-])(\d+)", e):  # NN + NN, NN - NN
        a, sign, b = m.groups()
        line, r = op(int(a), sign, int(b))
        lines = [line]
    else:
        raise ValueError(f"no procedure for {expression!r}")
    return "\n".join(lines + [f"FINAL: {r}"]), r


STYLES = {"chunk": chunk, "chunk2": lambda e: chunk(e, uniform=True),
          # chunk2 with one-digit products written out (`56 * 7 = 350 + 42 = 392`): after chunk2, most remaining
          # fold-0 errors were one-step products. Worst case over every NN * NN - NN question: 122 tokens.
          "chunk3": lambda e: chunk(e, expand=True, uniform=True),
          # chunk3 without spaces (control for chunk4: same steps, 25 fewer tokens in the worst case)
          "chunk3ns": lambda e: (lambda c, r: (nospace(c), r))(*chunk(e, expand=True, uniform=True)),
          "chunk4": chunk4,
          # chunk3ns traces under a prompt that allows ` redo` (for --aug retry: learn to catch and redo a slip)
          "chunk3nsr": lambda e: (lambda c, r: (nospace(c), r))(*chunk(e, expand=True, uniform=True)),
          "rev": rev,
          "revc": lambda e: rev(e, pairs=True)}


def slip(v: str, rng: random.Random) -> str:
    """A plausible slip of a computed value: one digit one off (the first digit half the time, where the held-out
    slips were), same length, no new leading zero."""
    while True:
        i = 0 if rng.random() < 0.5 else rng.randrange(len(v))
        d = int(v[i]) + rng.choice([-1, 1])
        if not 0 <= d <= 9 or (i == 0 and d == 0 and v[0] != "0" and len(v) > 1):
            continue
        w = v[:i] + str(d) + v[i + 1:]
        if w != v:
            return w


def retry_variants(completion: str, rng: random.Random, k: int) -> list[tuple[str, str]]:
    """Up to k (prefix, rest) pairs for --aug retry. One value written right after an `=` in a step is replaced by a
    slip; the rest is ` redo <step>=<right value>`, the rest of that line, and the remaining lines unchanged:
        prefix `78*9=630+72=602`, rest ` redo 630+72=702\n78*7=...\nFINAL: 7498`
    The slip is in the prefix, which src.sft appends to the prompt: no loss on it, so the model never learns to slip,
    only to notice a slip and redo the step."""
    lines = completion.split("\n")
    spots = []
    for li, line in enumerate(lines[:-1]):  # steps only, not the FINAL line
        for m in re.finditer(r"=(\d+)", line):
            op_start = max(line.rfind(c, 0, m.start()) for c in ":,=") + 1  # the step: since the last : , = or start
            spots.append((li, m.start(1), m.end(1), op_start))
    out = []
    for li, s, e, op_start in rng.sample(spots, min(k, len(spots))):
        line, v = lines[li], lines[li][s:e]
        prefix = "\n".join(lines[:li] + [line[:s] + slip(v, rng)])
        rest = "\n".join([f" redo {line[op_start:s - 1]}={v}{line[e:]}"] + lines[li + 1:])
        out.append((prefix, rest))
    return out


def check_prompt(style: str):
    """The worked examples in the style's prompt must be exactly what the procedure writes."""
    system = PROMPTS[style]["system"]
    examples = re.findall(r"Problem: (.+)\n((?:.+\n)*?FINAL: -?\d+)", system)
    assert examples, f"prompt {style} has no worked examples"
    for problem, body in examples:
        want, _ = STYLES[style](problem)
        assert body == want, f"prompt example for {problem} differs from the procedure:\n{body}\n---\n{want}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="chunk", choices=sorted(STYLES))
    ap.add_argument("--split", default="train", help="train questions only (train, train_fit, train_nofoldK, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug", choices=["commute", "retry"], default=None,
                    help="commute: also write each NN * NN - NN train question's trace with the factors' roles swapped "
                         "(same question and label; chunk4 only). retry: also write --retries copies of each train "
                         "question's trace with one slipped value followed by ` redo` and the step (chunk3nsr only)")
    ap.add_argument("--retries", type=int, default=1, help="retry examples per question (--aug retry)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.style in PROMPTS:
        check_prompt(args.style)
    prompt = args.style if args.style in PROMPTS else "chunk"
    from src.modeling import load_tokenizer
    tok = load_tokenizer()

    rows = load_rows(args.split)
    assert rows and all(r["id"].startswith("train_") and r.get("answer") is not None for r in rows), "train only"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lengths = collections.defaultdict(list)
    rng = random.Random(args.seed)
    n_retry = 0
    with open(out / "data.jsonl", "w") as f:
        for r in rows:
            completions = [STYLES[args.style](r["expression"])]
            if args.aug == "commute" and r["template"] == "NN * NN - NN":
                assert args.style == "chunk4", "--aug commute is written for chunk4"
                extra = chunk4(r["expression"], commute=True)
                if extra[0] != completions[0][0]:
                    completions.append(extra)
            for completion, ans in completions:
                assert ans == int(r["answer"]), f"{r['id']}: procedure gives {ans}, label {r['answer']}"
                n = len(tok(completion + "<|im_end|>", add_special_tokens=False)["input_ids"])
                assert n <= MAX_TOKENS, f"{r['id']}: {n} tokens"
                lengths[r["template"]].append(n)
                f.write(json.dumps({"id": r["id"], "expression": r["expression"], "template": r["template"],
                                    "difficulty": r["difficulty"], "completion": completion, "n_tokens": n}) + "\n")
            if args.aug == "retry":
                assert args.style == "chunk3nsr", "--aug retry is written for chunk3nsr"
                for prefix, rest in retry_variants(completions[0][0], rng, args.retries):
                    assert rest.split("\n")[-1] == f"FINAL: {int(r['answer'])}"
                    n = len(tok(prefix + rest + "<|im_end|>", add_special_tokens=False)["input_ids"])
                    assert n <= MAX_TOKENS, f"{r['id']} retry: {n} tokens"
                    n_retry += 1
                    f.write(json.dumps({"id": r["id"], "expression": r["expression"], "template": r["template"],
                                        "difficulty": r["difficulty"], "prefix": prefix, "completion": rest,
                                        "n_tokens": n, "retry": True}) + "\n")
    stats = {"prompt": prompt, "style": args.style, "aug": args.aug, "split": args.split, "rows": len(rows),
             "retry_rows": n_retry,
             "tokens": {t: {"mean": round(sum(v) / len(v), 1), "max": max(v)} for t, v in sorted(lengths.items())}}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
