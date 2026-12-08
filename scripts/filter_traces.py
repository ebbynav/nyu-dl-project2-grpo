"""Training-data filtering: keep correct sampled traces (src.rft samples.jsonl) written in a target style.

Grows a new trace style from the model's own outputs. Sample many completions with the style's prompt (src.rft),
then keep the correct ones that follow the style. For `NN * NN - NN` under style `decomp3`, a trace is kept only if
- the product is split into tens and ones (`a * 80 + a * 6`), or a round number is multiplied by its tens digit and
  then by 10 (`29 * 70 = 29 * 7 * 10`);
- there is no subtractive split (`76 * (100 - 5)`, `58 * 90 - 58 * 1`), which the error analysis shows fails often;
- the final subtraction is done in two parts, first the tens and then the ones (`4902 - 48 = 4862 - 8 = 4854`),
  whenever the subtracted number has a nonzero ones digit.
The other templates are kept as sampled (their error rate is already below 0.1%). The checks are regular expressions
on the trace text and use no arithmetic; correctness comes from src.rft (the train label).

usage: python scripts/filter_traces.py SAMPLES.jsonl [SAMPLES.jsonl ...] --out DIR [--style decomp3] [--keep 4]
writes DIR/data.jsonl (src.rft format, for src.sft) and DIR/stats.json (prompt and coverage)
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
from src.data import load_split  # noqa: E402

SUBTRACTIVE_SPLIT = re.compile(r"\(\s*\d+\s*-\s*\d+\s*\)|\*\s*\d+\s*-\s*\d+\s*\*\s*\d")


def decomp3_ok(expression: str, completion: str) -> tuple[bool, str]:
    a, b, c = (int(x) for x in re.findall(r"\d+", expression))
    body = [l.strip() for l in completion.strip().split("\n")[:-1] if l.strip()]
    if not body:
        return False, "empty"
    if SUBTRACTIVE_SPLIT.search(completion):
        return False, "subtractive split"
    first = body[0]
    if not ("+" in first or re.search(r"\*\s*10\b", first)):
        return False, "product not split"
    last = body[-1]
    if c % 10:
        if not re.fullmatch(rf"\d+ - {c} = \d+ - {c % 10} = \d+", last):
            return False, "one-step subtraction"
    elif not re.fullmatch(rf"\d+ - {c} = \d+", last):
        return False, "subtraction form"
    return True, "ok"


STYLES = {"decomp3": decomp3_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", default="decomp3", choices=sorted(STYLES))
    ap.add_argument("--keep", type=int, default=4, help="max distinct kept traces per question")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    check = STYLES[args.style]
    train = {r["id"]: r for r in load_split("train")}
    prompts = {json.loads((Path(p).parent / "stats.json").read_text())["prompt"] for p in args.samples}
    assert prompts == {args.style}, f"samples were drawn with prompts {prompts}, not {args.style}"

    by_q, reasons = collections.defaultdict(dict), collections.Counter()
    for path in args.samples:
        for line in open(path):
            s = json.loads(line)
            r = train[s["id"]]  # KeyError for anything that is not a train question
            if not s["correct"]:
                continue
            ok, why = (True, "other template") if r["template"] != "NN * NN - NN" else check(r["expression"], s["completion"])
            reasons[why] += 1
            if ok:
                by_q[s["id"]].setdefault(s["completion"].strip(), s["n_tokens"])

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cover = collections.Counter()
    with open(out / "data.jsonl", "w") as f:
        for qid, traces in sorted(by_q.items()):
            r = train[qid]
            items = sorted(traces.items())
            rng.shuffle(items)
            for completion, n_tokens in items[: args.keep]:
                f.write(json.dumps({"id": qid, "expression": r["expression"], "template": r["template"],
                                    "difficulty": r["difficulty"], "completion": completion, "n_tokens": n_tokens}) + "\n")
            cover[r["template"]] += 1
    stats = {"prompt": args.style, "sources": args.samples, "keep": args.keep,
             "questions_covered": dict(sorted(cover.items())), "correct_samples_by_check": dict(reasons.most_common())}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
