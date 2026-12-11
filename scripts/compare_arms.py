"""Compare held-out arms (scripts/pipelines/fold_arm.sh outputs) on everything they measured, LABELED splits only.

For each arm directory (adapter/, eval_<split>/, samp15_*):
    greedy      correct / n, strict format rate, truncations (eval_<split>/summary.json)
    margins     NLL, questions with a reference token below p=0.9 / 0.99, expected correct at T=1.5
                (adapter/margins_<split>.json, scripts/margins.py)
    sampling    T=1.5 samples scored on the arithmetic only: the FIRST `FINAL:` value against the label. Raw pass@1
                at T=1.5 is dominated by junk written after a correct FINAL line, which greedy never produces, so
                samples are split into wrong digits (the first FINAL value is wrong or missing) and junk only (the
                first FINAL value is right but the completion is not). Each wrong-digit sample is attributed to the
                first step whose own arithmetic is wrong (a multiplication part, or a sum or difference by operand
                lengths), or to `copy/other` when every step is right on its own operands.
usage: python scripts/compare_arms.py ARM_DIR [ARM_DIR ...]
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_rows  # noqa: E402


def malformed(completion: str) -> bool:
    """A token outside the trace alphabet (`160+forty`, `r24_genre`, `ICIAL: 111`): sampling noise at T=1.5 that a
    greedy decode never produces, so it is not counted as an arithmetic error."""
    lines = completion.split("\n")
    return not (re.fullmatch(r"FINAL: \d+", lines[-1]) and all(re.fullmatch(r"[0-9+\-*=rc]+", x) for x in lines[:-1]))


def first_bad_step(completion: str) -> str:
    """The kind of the first step that is wrong on its own operands (rev and revc traces); `copy` when every step is
    right on its own operands (a value carried wrongly from one line to the next, or to FINAL)."""
    for line in completion.split("\n"):
        if line.startswith("FINAL"):
            break
        for m in re.finditer(r"(\d+)\*(\d)=(\d+)\+(\d+)=", line):
            x, d, a, b = map(int, m.groups())
            t, o = divmod(x, 10)
            if a != t * 10 * d or b != o * d:
                return "mul part"
        if m := re.fullmatch(r"(\d)\*(\d)=(\d+)", line):
            if int(m.group(1)) * int(m.group(2)) != int(m.group(3)):
                return "table fact"
        for m in re.finditer(r"(\d+)([+-])(\d+)=[rc]\d*=(\d+)", line):
            x, sign, y, v = m.groups()
            if int(v) != (int(x) + int(y) if sign == "+" else int(x) - int(y)):
                return f"{'add' if sign == '+' else 'sub'} {len(x)}{sign}{len(y)}"
    return "copy"


def sampling(arm: Path):
    f = arm / "samp15_samples.jsonl"
    if not f.exists():
        return None
    samples = [json.loads(line) for line in open(f)]
    split = json.loads((arm / "samp15_stats.json").read_text())["split"]
    assert split != "test", "labeled splits only"
    labels = {r["id"]: int(r["answer"]) for r in load_rows(split)}
    wrong, noise, junk, steps = 0, 0, 0, collections.Counter()
    for s in samples:
        first = re.search(r"FINAL:\s*(-?\d+)", s["completion"])
        if first is not None and int(first.group(1)) == labels[s["id"]]:
            junk += not s["correct"]
        elif malformed(s["completion"].split("\nFINAL: ")[0] + "\n" + (f"FINAL: {first.group(1)}" if first else "")):
            noise += 1
        else:
            wrong += 1
            steps[first_bad_step(s["completion"])] += 1
    return split, len(samples), wrong, noise, junk, steps


def main():
    rows = []
    for arm in map(Path, sys.argv[1:]):
        for ev in sorted(arm.glob("eval_*/summary.json")):
            split = ev.parent.name.removeprefix("eval_")
            g = json.loads(ev.read_text())
            mfile = arm / "adapter" / f"margins_{split}.json"
            m = json.loads(mfile.read_text())["total"] if mfile.exists() else {}
            rows.append((arm.name, split, f"{g['correct']}/{g['n']}", f"{g.get('strict_format_rate', 0):.3f}",
                         g.get("truncated", "?"), f"{m.get('nll', float('nan')):.3f}", m.get("q_p<0.9", "?"),
                         m.get("q_p<0.99", "?"), f"{m.get('T1.5_expected_correct', float('nan')):.1f}"))
    print("arm | split | greedy | strict | trunc | NLL | q p<0.9 | q p<0.99 | T1.5 exp. correct")
    for r in rows:
        print(" | ".join(map(str, r)))
    print("\narm | sampled split | samples | wrong digits (clean trace) | noise token in trace | junk after right "
          "FINAL | first wrong step")
    # totals per recipe over held-out folds: arm dirs named foldK_<recipe> or fK_<recipe>
    tot = collections.defaultdict(lambda: collections.Counter())
    for arm in map(Path, sys.argv[1:]):
        recipe = re.sub(r"^(fold\d|f\d)_", "", arm.name)
        for ev in arm.glob("eval_fold*/summary.json"):
            g = json.loads(ev.read_text())
            tot[recipe]["folds"] += 1
            tot[recipe]["misses"] += g["n"] - g["correct"]
            tot[recipe]["n"] += g["n"]
            mfile = arm / "adapter" / f"margins_{ev.parent.name.removeprefix('eval_')}.json"
            if mfile.exists():
                tot[recipe]["q_p<0.99"] += json.loads(mfile.read_text())["total"].get("q_p<0.99", 0)
        s = sampling(arm)
        if s:
            split, n, wrong, noise, junk, steps = s
            print(f"{arm.name} | {split} | {n} | {wrong} | {noise} | {junk} | "
                  + ", ".join(f"{k} {v}" for k, v in steps.most_common()))
            if split.startswith("fold"):
                tot[recipe].update({"samples": n, "wrong": wrong, "noise": noise, "junk": junk})
    if any(t["folds"] > 1 or t["samples"] for t in tot.values()):
        print("\nrecipe totals over held-out folds | folds | greedy misses | q p<0.99 | samples | wrong digits | noise "
              "| junk")
        for recipe, t in sorted(tot.items()):
            print(f"{recipe} | {t['folds']} | {t['misses']}/{t['n']} | {t['q_p<0.99']} | {t['samples']} | "
                  f"{t['wrong']} | {t['noise']} | {t['junk']}")


if __name__ == "__main__":
    main()
