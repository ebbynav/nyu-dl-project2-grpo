"""How sure a model is of its own greedy completions, on any split (no labels used, no answer computed).

For each question: the greedy completion (the submission decode: src.modeling.greedy_config, 128 new tokens), the
lowest top-1 probability over its tokens (`min_p1`), where that token is (`at`: its line up to the token, the token
in brackets) and the runner-up, and self-consistency flags that only compare the model's own strings: a sum written
after `r` whose reversed digits differ from the number after it, or a FINAL value that differs from the last line's
number. On test this is a diagnosis tool only (which step types the model is unsure of); it is never used to pick a
model or an answer.
One model is loaded at a time: two models in one MPS process ran out of memory (Dec 10).
usage: python scripts/self_conf.py ADAPTER SPLIT OUT.jsonl [BATCH]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_rows  # noqa: E402
from src.modeling import greedy_config, load_model, load_tokenizer, read_run_config, stop_token_ids  # noqa: E402
from src.prompts import render  # noqa: E402


def consistency(completion: str) -> list[str]:
    lines = completion.split("\n")
    bad = [f"reverse {m.group(0)}" for line in lines[:-1] for m in re.finditer(r"=r(\d+)=(\d+)", line)
           if m.group(1)[::-1].lstrip("0") != m.group(2).lstrip("0")]
    if len(lines) >= 2:
        last = re.findall(r"=(\d+)$", lines[-2])
        fin = re.fullmatch(r"FINAL: (\d+)", lines[-1])
        if last and fin and last[0] != fin.group(1):
            bad.append(f"final {last[0]} vs {fin.group(1)}")
    return bad


def main():
    adapter, split, out = sys.argv[1:4]
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    tok = load_tokenizer()
    tok.padding_side = "left"
    model = load_model(adapter, tok=tok)
    prompt = read_run_config(adapter)["prompt"]
    cfg = greedy_config(tok, 128)
    cfg.return_dict_in_generate = True
    stops = set(stop_token_ids(tok))

    class Top2(LogitsProcessor):
        """Keeps only each step's top-2 probabilities: output_scores keeps the whole vocabulary for every step
        (~2 GB per batch of 25), which ran the Mac's GPU out of memory."""
        def __call__(self, input_ids, scores):
            t = scores.float().softmax(-1).topk(2, dim=-1)
            self.values.append(t.values.cpu())
            self.indices.append(t.indices.cpu())
            return scores
    rows = load_rows(split)
    with open(out, "w") as f, torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            enc = tok([render(tok, r["expression"], prompt) for r in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            rec = Top2()
            rec.values, rec.indices = [], []
            g = model.generate(**enc, generation_config=cfg, logits_processor=LogitsProcessorList([rec]))
            seqs = g.sequences[:, enc["input_ids"].shape[1]:].cpu()
            values, indices = torch.stack(rec.values, 1), torch.stack(rec.indices, 1)
            for b, r in enumerate(batch):
                ids = seqs[b].tolist()
                cut = next((j for j, t in enumerate(ids) if t in stops), len(ids))
                n = min(cut + 1, len(ids))
                p1 = values[b, :n, 0].tolist()
                j = min(range(n), key=lambda k: p1[k])
                comp = tok.decode(ids[:cut], skip_special_tokens=True)
                f.write(json.dumps({
                    "id": r["id"], "template": r["template"], "completion": comp,
                    "pred": (re.findall(r"FINAL: (-?\d+)", comp) or [None])[-1],
                    "min_p1": round(min(p1), 4),
                    "at": tok.decode(ids[:j]).split("\n")[-1] + "[" + tok.decode(ids[j:j + 1]) + "]",
                    "runner_up": tok.decode([indices[b, j, 1].item()]),
                    "inconsistent": consistency(comp)}) + "\n")
            f.flush()
            print(f"{min(i + bs, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
