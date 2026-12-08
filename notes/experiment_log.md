# Experiment log (Project 2)

Validation numbers come from `src/infer.py` (greedy, 128 tokens, float32). Test answers are never computed.

## Dec 7: our team's earlier submissions (by Dhanush), compared row by row

| Submission | Public | Notes |
|---|---|---|
| grpo_baseline | 0.467 | Agrees with v1 on 192 of 200 easy, differs on 113 of 200 medium and 198 of 200 hard: fails almost all hard |
| sft_grpo_v1 | 0.956 | 172 of 180; misses most likely `NN * NN - NN` |
| v2 | 0.800 | Differs from v1 on 119 rows, including 48 of 100 `NN + NN`: basic addition broke |

## Dec 7: frozen base model, validation (Mac MPS, float32)

| Prompt | Acc | Easy | Medium | Hard | No FINAL | Notes |
|---|---|---|---|---|---|---|
| basic | 0.497 | 1.00 | 0.42 | 0.07 | 3 | Strict and lenient parsers disagree on 264; no reasoning, so NN+N*N and NN*NN-NN get 0.00 |
| steps | 0.707 | 0.84 | 0.47 | 0.81 | 18 | NN+N*N 0.04 (answers directly, ignoring precedence) |
| decomp | 0.737 | 0.83 | 0.54 | 0.84 | 57 | 91% correct when it answers; NN*N 0.10 is all format (stops after `17 * 9 = 153`) |
| decomp2 | 0.730 | 0.81 | 0.73 | 0.65 | 29 | Splitting one-digit products hurts (57*8 written as 46*8+6*8) |

**Takeaways:**
- The starter-style prompt alone, about 0.50, matches the supplied GRPO baseline (0.467 public). The baseline barely moved the model.
- The `decomp` prompt's remaining errors are mostly missing `FINAL` lines (fixed by SFT) and one-shot NN*NN products.
- A few completions copy the example's `FINAL: 156`.
