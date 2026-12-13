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

## Dec 8: wave 1, run in parallel on Colab, Kaggle and NYU HPC

All arms share the same rejection-sampled traces (`runs/p1/rft_decomp`, decomp prompt, 16 samples per train question).
SFT and GRPO train on `train_fit` (1,500 questions); the dev holdout (50 per template) and val are only evaluated.
GRPO default recipe:
- partial-credit reward, G=8, 32 prompts per step;
- 128 tokens, T=1.0;
- dr_grpo loss, no reward scaling, beta 0;
- lr 2e-5, 3 epochs.

| Where | Arm | Question it answers |
|---|---|---|
| Colab (L4, bf16) | `p1/sft_all_r1` | SFT-only row of the report |
| Colab | `p1/grpo_all_r1` | Our recipe, from the SFT adapter |
| Colab | `p1/grpo_starter` | The starter baseline reimplemented: basic prompt, q,v r8, reward 1/0.1/0, G=4, 64 tokens, KL 0.04 |
| HPC (A100, bf16) | `hpc/lora_{all_r1,qv_r8,attn4_mlp1,mlp_r2}` | Controlled variation: LoRA placement. Same SFT then GRPO recipe; only the adapter changes |
| HPC (A100, bf16) | `hpc/reward_starter` | Partial-credit vs the starter's reward, from the same SFT adapter |
| HPC | `hpc/g16` | G=16 vs 8, with the same completions per step |
| HPC | `hpc/grpo_only` | GRPO from the base model, without SFT: what does SFT buy? |
| HPC | `hpc/beta04` | KL 0.04 vs none |
| HPC | `hpc/oversample` | Curriculum: `NN * NN - NN` questions 3x and `NN * N` 2x in GRPO. The SFT model already samples about 97% correct, so most groups give no gradient |

The LoRA-placement arms all run on HPC A100s, so the hardware is the same within that comparison. The HPC
`lora_all_r1` arm also checks Colab's `all_r1` run across hardware (L4 there). Kaggle waits on phone verification
of the account (GPU and internet are off until then); it will take seeds and later ablations.

## Dec 8: rejection sampling (Colab L4, decomp prompt, 16 samples at T=0.8 per train question, 290 s)

| Template | pass@1 | pass@16 | Distinct correct traces kept (at most 4 per question) |
|---|---|---|---|
| `NN + NN` / `NN - NN` | 0.75 / 0.72 | 1.00 / 0.99 | 594 / 550 |
| `NN * N` | 0.32 | 0.96 | 542 |
| `NN + N * N` | 0.71 | 1.00 | 714 |
| `(NN - NN) * N` | 0.94 | 1.00 | 317 |
| `NN * NN - NN` | 0.37 | 0.91 | 609 |

- 3,326 traces in all. `NN * N`'s low pass@1 is mostly the missing `FINAL` line, which SFT fixes.
- `NN * NN - NN`: 28 of 300 questions have no correct sample in 16 tries.
- Among all its samples, one-shot products (`33 * 50 = 1650`) are right 49% of the time and decomposed ones
  (`76 * 92 = 76 * 90 + 76 * 2 = ...`) 42%: the base model slips on partial products too.
- The kept traces are 406 decomposed and 201 one-shot. Which style GRPO converges to, and which is more reliable after
  training, is a question for wave 2.

## Dec 8: SFT-only adapter `p1/sft_all_r1` (Colab L4, bf16; all_r1, 549,888 params; 2 epochs on the train_fit traces, 242 s)

| Split | Acc | Easy | Medium | Hard | `NN * N` | `NN * NN - NN` | Format | Tokens (mean / max) |
|---|---|---|---|---|---|---|---|---|
| val | **0.983 (295/300)** | 1.00 | 0.99 | 0.96 | 0.98 | 0.92 | strict 1.000, 0 truncated | 25.5 / 74 |
| dev | 0.990 (297/300) | 1.00 | 1.00 | 0.97 | 1.00 | 0.94 | strict 1.000, 0 truncated | 27.2 / 76 |

SFT fixes the format completely. The remaining errors are almost all `NN * NN - NN` products, which is what GRPO has to fix.

## Dec 8: our GRPO recipe from the SFT adapter, `p1/grpo_all_r1` (Colab L4, 138 steps, about 37 min)

| Model | val | dev | val + dev | `NN * NN - NN` val / dev | Mean tokens |
|---|---|---|---|---|---|
| SFT only | 295 | 297 | **592/600** | 0.92 / 0.94 | 25.5 |
| + GRPO (partial reward, G=8, T=1.0, lr 2e-5, beta 0) | 294 | 293 | 587/600 | 0.92 / 0.86 | 29.7 |

GRPO did not help, and on dev it hurt.
- Sampled accuracy during training was about 0.97–0.99, so most groups were all correct and carried no advantage.
- It moved `NN * NN - NN` almost entirely to decomposed products (48/50 on val, 49/50 on dev, against 35 and 45 for SFT).
- The new errors are mostly digit slips in the final subtraction: `1080 - 74 = 906`, `1925 - 25 = 1890`,
  `1820 - 11 = 1709`, and `790 - 79 = 71` on `NN * N`.
- Suspects:
  - Partial credit pays near misses: `1890` for `1900` earns 0.385. The `hpc/reward_starter` arm tests this.
  - Little signal per step. The `hpc/oversample` arm tests this.
  - Drift from the SFT policy at T=1.0. The `hpc/beta04` arm tests this.
- Next: evaluate the saved checkpoints (every 25 steps) to see whether the drop is gradual. Select on val + dev
  together (600 questions), because one model's errors per split are only 3–7.

### Checkpoints of `p1/grpo_all_r1` (greedy val/dev; `scripts/pipelines/eval_ckpts.sh`)

| Step | val | dev | val + dev |
|---|---|---|---|
| SFT (step 0) | 295 | 297 | 592 |
| 25 | 294 | 297 | 591 |
| 50 | 294 | 297 | 591 |
| 75 | 296 | 298 | 594 |
| 100 | 296 | 297 | 593 |
| **125** | **298** | **298** | **596** |
| 138 (final) | 294 | 293 | 587 |

- Step 138 reproduces the final adapter's evaluation exactly, so the evaluation is deterministic.
- The learning rate is *constant* at 2e-5 after warmup (`constant_with_warmup`), so the policy keeps moving to the
  last step. Neighbouring checkpoints differ by 3–9 questions on 600, which is roughly noise. A run's last step is
  not its best.
- About a quarter of the late steps have grad norm 0 (every group all correct). The signal is sparse.
- Changes for wave 2:
  - Decay the learning rate (cosine to 0) or keep an EMA of the LoRA weights.
  - Save every 10 steps and pick the checkpoint by val + dev.
  - Concentrate the batch on questions that still fail, through oversampling or dropping all-correct groups.
- Candidate: `checkpoint-125` (596/600). Its test CSV is at `ckpt_eval/submission_test_ckpt125.csv`; it has not been submitted.

### Starter-baseline GRPO reimplementation, `p1/grpo_starter` (Colab L4, 138 steps, about 12 min)
Settings: basic prompt, q,v r8 (540,672 params), reward 1/0.1/0, G=4, 64 completion tokens, KL 0.04. No SFT.

- **val 224/300 (0.747).** Dhanush's starter submission scored 0.467 on public.
- By template:

  | Template | Accuracy |
  |---|---|
  | `NN + NN`, `NN - NN`, `NN * N`, `(NN - NN) * N` | 1.0 |
  | `NN + N * N` | 0.38 |
  | `NN * NN - NN` | 0.10 |

- It answers in one line with no working (`66 * 78 - 26 = 5028`), mean 21.6 tokens. It fails wherever a single step
  is beyond the model: the 2-digit × 2-digit product, and precedence in `NN + N * N`.
- That gap is the case for the decomposition prompt plus RFT. SFT alone reaches 0.983.

## Dec 8: first submission, and narrowing down the gap

**Submission:** GRPO `checkpoint-125` scored **public 0.96111 (173/180)**. Our val + dev estimate was 596/600 (99.3%),
which predicts about 1–3 public misses, not 7.

**Checks that found nothing wrong**, all without computing any test answers:
- Our data files are identical to Kaggle's (sizes, Dec 3 timestamps).
- Every CSV row has the right id, expression and parsed prediction.
- Test inputs match val and train: same six templates at 100 each, same operand ranges, no negative differences.
- The model's test outputs look normal: strict format on every row, no truncation, mean 29 tokens.
- Step 125 and step 138 disagree on 2.3% of test, against 1.7–2.3% of val and dev, so test isn't harder for the model.
- One difference: on `NN * NN - NN` the model multiplies in one step on 14% of test against 4% of val + dev. These are
  round-number operands, which test has more of, and the model gets them right on val + dev (4/4).

**Noise:** identical SFT on L4 and A100 scored 592 and 588 of 600. Every GRPO variant so far lands at 591–596.
A gap of a few questions on val + dev is noise.

**Rules (rule 3):** "additional generated labeled arithmetic problems are prohibited". So no Project 1-style
augmentation (operand swaps, new numbers, sub-problems). Allowed: prompt design, filtering, reweighting, curriculum,
reward design, and model-generated traces for the 1,800 train questions.

**Step-level error analysis** (`scripts/error_taxonomy.py`), 28,800 train samples at T=0.8 from `checkpoint-125`
(`runs/ei/rft2/samples.jsonl`):
- Every template except `NN * NN - NN` is at 0.06% error or less. `NN * NN - NN` is at 4.5%.
- First wrong steps on the hard template:

  | Step | Occurrences | Error rate |
  |---|---|---|
  | Final `NNNN - NN` with 3 borrows (`3040 - 53`) | 228 | **20%** |
  | Final `NNNN - NN` with 2 borrows | 1,806 | 2.9% |
  | Partial sum `NNNN + NNN` with 2 carries | 103 | **17.5%** |
  | `NNN - NN` with borrows (product below 1000) | | 3–4% |
  | Round-number split (`76 * 90 = 76 * (100 - 5)`) | | 1.8% |
  | One-step `NN * NN` | | 2.7% |

- `NN * N` steps are almost perfect: 5 errors in 8,243.

**Expert iteration round 2:** SFT on round-2 traces gave val 295, dev 288 (583); round 1 + round 2 gave 295 + 295
(590). Round 1 alone was 592. No gain. GRPO from `sft_r12` is running.

**Format probe** (greedy, 10–12 hard train questions):

| Model + prompt | Correct |
|---|---|
| Base model, `decomp` | 6/10 |
| Base model, `decomp3` | 7/10 |
| Base model, `decomp4` | 2/10 (it drops the ones part) |

- The base model never does the two-part add or subtract from the examples.
- The step-125 model with `decomp3` keeps its style, picks up the round-number `x 10` trick, and tries the two-part
  subtraction once.
- So the new style has to be grown: sample many completions and keep the correct ones written in that style.

### HPC wave 1 (A100, val + dev of 600)

| Arm | SFT | + GRPO |
|---|---|---|
| LoRA all_r1 | 588 | 591 |
| LoRA qv_r8 | 586 | 593 |
| LoRA attn_r4 + mlp_r1 (955k) | 591 | **595** |
| LoRA mlp_r2 | 590 | 591 |
| Starter reward (no partial credit), from p1 SFT | – | 593 |
| G = 16, from p1 SFT | – | 593 |
| KL 0.04, from p1 SFT | – | 593 |
| Oversample hard templates, from p1 SFT | – | 593 |
| GRPO only, no SFT (decomp prompt) | – | **560** |

- Every arm with SFT lands at 591–595, within noise.
- Leaving out the SFT warm start costs about 35 questions.

### Expert iteration (`runs/ei`, Colab L4)
- SFT on round 1 + round 2 traces scores 590. GRPO from it uses cosine decay and saves every 10 steps.
- With cosine decay, checkpoints 70–138 all score exactly 591 (296 + 295). The decay removes checkpoint-to-checkpoint
  noise, but the level is unchanged.
- Train saturation: of the 1,500 train_fit questions, only **27** have a pass rate below 1 under checkpoint-125 (16
  samples, T=0.8). GRPO on train has almost no signal left, so the remaining errors are generalisation errors on
  unseen hard questions.

### Format bootstrap, first data
- Base model with `decomp3`, 32 samples per train question:

  | Template | pass@1 |
  |---|---|
  | `NN * NN - NN` | 0.32 |
  | `NN + N * N` | 0.26 (the two-part instruction confuses it) |

- Only 182 correct hard samples pass the style filter, covering 25/300 questions. The rest fail the filter: one-step
  subtraction 1,447, product not split 978, subtractive split 467.

### Narrowing the gap: out-of-fold estimate (Dec 8)
- 5-fold out-of-fold SFT, old recipe (model's own traces, all_r1): **1758/1800 = 97.7%**.
  - 39 of the 42 misses are `NN * NN - NN`, which is at **87%** out of fold; every other template is at about 100%.
  - At that rate, about 4 misses on the 30 hard-template public questions are expected. Public 173/180 is in line
    with it; the 596/600 of checkpoint-125 on val + dev was partly selection luck.
- Old recipe, SFT then GRPO, on held-out folds:

  | Fold | Score | Hard template |
  |---|---|---|
  | 1 | 358/360 | 0.967 |
  | 2 | 347/360 | 0.800 |

  GRPO's held-out gain is inconsistent.

### Scripted traces (team decision Dec 8; `scripts/make_traces.py`)
Fold-0 test: SFT only, all_r1, 4 epochs, trained on train without fold 0.

| Traces | fold0 | Hard (fold0) | val | Hard (val) |
|---|---|---|---|---|
| Old recipe (model's own traces) | 353/360 | 0.883 | 290/300 | 0.84 |
| `chunk` (branching borrow/carry) | 347/360 | 0.800 | 289/300 | 0.78 |
| `chunk2` (branch-free) | **355/360** | **0.933** | **296/300** | **0.92** |

- Lining the wrong `chunk` traces up against the reference shows the errors were the **decisions** (borrow or not,
  carry or not), not the arithmetic.
- `chunk2` removes every branch: the low chunk is always written with 3 digits, subtraction always borrows, and the
  carry is always that chunk's first digit.
- (The chunk2 commit message says chunk scored 283/300 on val; the correct figure is 289/300.)

Products written out (`chunk3`: `56 * 7 = 350 + 42 = 392`); over every possible `NN * NN - NN` question the longest
trace is 122 tokens. SFT only, trained on train without fold 0:

| Variant | fold0 | val |
|---|---|---|
| `chunk2`, 8 epochs | 355/360 (hard 0.967, `NN * N` 0.950) | 296/300 |
| `chunk3`, 8 epochs | 358/360 (hard **1.000**) | 297/300 |
| `chunk3`, 12 epochs | **359/360** | **299/300** |

The few errors left are scattered: `640 + 64 = 604`, `11 + 87 = 108`, `53 + 6 = 69` (a copy slip), `270 + 27 = 397`.

`chunk3`, 12 epochs, more evidence (Dec 8):

| Model | Held-out | val | Notes |
|---|---|---|---|
| Trained without fold 1 (HPC A100, SFT took 8 min) | fold1 **360/360** | 299/300 | |
| Trained on all 1,800 (`c3e12_s0`, Colab L4, 66 min) | n/a | **299/300** | the candidate; test CSV made, not submitted |

The candidate's one val miss: `70 * 87 - 34` writes `56 + 4 + 0 = 50` (should be 60).

### Near-miss analysis (`scripts/margins.py`)
Greedy accuracy on 300-360 questions moves by 1-2 between good models, which is noise. `margins.py` feeds each
labelled held-out question's scripted reference trace to the model teacher-forced and records, for every completion
token, the probability of the reference token and whether it is the top choice. Greedy decoding reproduces the
reference exactly when every reference token is the top choice, so "flips" are the actual errors and tokens with
p < 0.9 or p < 0.99 are near-misses. Test questions are refused (no test answer is ever computed).

Validation check on the candidate: 1 question with a flip (exactly the one greedy miss, at `56 + 4 + 0 = [6]`,
p = 0.20); 3 questions with a token below 0.9; 9 below 0.99; total NLL 2.15 over 11,763 tokens.

Near-misses of the fold-0 SFT variants (Colab A100, float32, `runs/near_f0`). Held-out fold 0 / validation:

| Model | Questions with a flip (= greedy errors) | Questions with a token p < 0.9 | p < 0.99 | NLL |
|---|---|---|---|---|
| `chunk2`, 8 epochs | 5 / 4 | 9 / 7 | 26 / 23 | 27.8 / 13.6 |
| `chunk3`, 8 epochs | 2 / 4 | 4 / 9 | 12 / 14 | 12.6 / 21.7 |
| `chunk3`, 12 epochs | **1 / 1** | **2 / 2** | **5 / 12** | **5.2 / 1.7** |

Flips match the greedy error counts exactly (355/296, 358/297, 359/299). The near-miss counts separate the variants
where accuracy cannot (`chunk3` e8 vs e12 differ by 1-2 errors but 2-4x in near-misses).

### Why GRPO after scripted SFT did nothing, and the fix
GRPO from the fold-0 `chunk3` e12 model at T = 1: `frac_reward_zero_std` = 1, loss and grad norm 0 at every logged
step. margins.py's temperature scan on its own training questions (1,440) explains it. The expected number of
groups of 8 with mixed rewards (the only groups GRPO learns from) at each T:

| T | expected correct samples | informative groups |
|---|---|---|
| 1.0 | 1439.7 / 1440 | 2.1 |
| 1.5 | 1394.3 | 323 |
| 2.0 | 549.3 | 1380 |
| 3.0 | 0 | 0 |

So GRPO needs a raised sampling temperature to get any signal. Runs: `grpo_t.sh 1.5` and `grpo_t.sh 2.0` from the
fold-0 model, judged by held-out near-misses.

GRPO at T = 2.0 from the fold-0 `chunk3` e12 model (135 steps, lr 2e-5 cosine, partial reward, G = 8; 37% of samples
correct, grad norm ~0.2; Colab A100, 25 min):

| Model | fold0 | val | Near-misses fold0 (flip / p<0.9 / p<0.99, NLL) | Near-misses val |
|---|---|---|---|---|
| SFT (start) | 359/360 | 299/300 | 1 / 2 / 5, 5.24 | 1 / 2 / 12, 1.71 |
| + GRPO T = 2.0 | 359/360 | 298/300 | 1 / 3 / 8, 3.84 | 2 / 7 / 10, 6.88 |

Checkpoints 25-135 all score 359 on fold 0 and 297-299 on val. T = 2.0 GRPO does not help and adds a few fragile
additions on val (`270 + 27 = 397`, `82 + 28 = 100`).

GRPO at T = 1.5 from the same fold-0 model (135 steps, otherwise as above; Colab A100, 25 min):

| Model | fold0 | val | Near-misses fold0 (flip / p<0.9 / p<0.99, NLL) | Near-misses val |
|---|---|---|---|---|
| SFT (start) | 359/360 | 299/300 | 1 / 2 / 5, 5.24 | 1 / 2 / 12, 1.71 |
| + GRPO T = 1.5 | 359/360 | 299/300 | 1 / 3 / 6, 4.81 | 1 / 2 / 11, 1.96 |

Every checkpoint (25-135) scores 359 / 299. Training signal: the share of correct samples at T = 1.5 rose from 0.96
(step 1) to ~0.99; 92% of groups had zero reward variance on average, mean grad norm 0.04. So GRPO at T = 1.5
sharpens the policy on train (sampling at T = 1.5 fails a quarter as often) and leaves the held-out behaviour
unchanged: it is the GRPO stage of the final recipe (`finals_g15.sh`: seed 0 from `c3e12_s0`, and seed 1 end to end).

## Dec 9 evening: final-recipe candidates on all train, and the next lever

`finals_g15.sh` (Colab A100; SFT 12 epochs ~9 min, GRPO T = 1.5 ~26 min). Test CSVs are made but not submitted; all four
pass the format checks (600 rows, ids in sample order, integers, no -999999).

| Candidate | val | val miss | Near-misses val (flip / p<0.9 / p<0.99, NLL) |
|---|---|---|---|
| `c3e12_s0` SFT (`runs/c3e12_s0_out`) | 299/300 | `70 * 87 - 34` (5056) | 1 / 3 / 9, 2.15 |
| `c3e12_s0` + GRPO T = 1.5 (`runs/c3e12_s0_g15_out/grpo`) | 299/300 | `70 * 87 - 34` | 1 / 4 / 5, 3.50 |
| `c3e12_s1` SFT (`runs/c3e12_s1_g15_out/sft`) | 299/300 | `78 * 97 - 68` (6498) | 1 / 4 / 10, 3.60 |
| `c3e12_s1` + GRPO T = 1.5 (`runs/c3e12_s1_g15_out/grpo`) | 299/300 | `78 * 97 - 68` | 1 / 3 / 7, 2.01 |

Test predictions of the candidates compared with each other (model outputs only, no labels): GRPO changes 1 answer
per seed, and the two seeds disagree on 5-7 of 600. With independent slips that means ~0.5% per model, about 3 test
misses each (1 public, 2 private). That is the gap to the top: same recipe, same level, slips land on different
questions.

**Where the slips are.** Pooled near-misses (p < 0.99 on the reference token) of every chunk3 model on held-out
questions: almost all are the first digit of a sum whose carry the model has to foresee before writing it
(`630 + 72 = [7]02`, `56 + 4 + 0 = [6]0`, `31 + 89 = 1[2]0`, `640 + 64 = [7]04`, `11 + 88 = [9]9`), plus a few
digit-copy confusions with repeated digits (`270 + 27`, `00 + 00 = 00[0]`) and one-digit products
(`12 * 5 = 50 + [1]0`).

**chunk4** (scripts/make_traces.py): the steps of chunk3 without spaces (a space before a digit is its own token:
121 -> 96 tokens), and before every such sum the one column that decides its carry, as a two-digit fact:
`78*9=630+72,3+7=10,702`, `5600+490:00+90=090,56+4+0,6+4+0=10,60`, `31+89,1+9=10,120`. Worst case 121 tokens.
Trace augmentation (`--aug commute`): a second trace of each NN * NN - NN train question with the factors' roles
swapped (`97*7`, `97*8` instead of `78*9`, `78*7`); same question and label, 298 extra traces. Arms on fold 0
(`fmt_f0.sh`): c4, c4aug, c3ns (control), c3a4m1 (more adapter capacity).

**Fold-0 format arms** (`fmt_f0.sh`, Colab A100, 4 arms in parallel, ~37 min; seed 0, 12 epochs; near-misses summed over
fold0 + validation, 660 questions):

| Arm | Correct | Flips | p<0.9 | p<0.99 | NLL |
|---|---|---|---|---|---|
| chunk3 (baseline) | 658 | 2 | 4 | 17 | 6.95 |
| **chunk3ns** (no spaces) | **660** | **0** | 5 | 25 | **2.40** |
| chunk3, attention r4 + MLP r1 | 658 | 2 | 8 | 21 | 4.39 |
| chunk4 (carry column first) | 657 | 3 | 6 | 20 | 8.04 |
| chunk4 + commuted traces | 657 | n/a | | | |

- chunk4 did not remove the slips; they moved to other steps (`158-76=0[8]2`, `92+98,2+8=10,1[9]0`,
  `00+00=00[0]`). The "foresee the carry" explanation is not the whole story: the slip rate looks like a floor of the
  model, wherever the digits are.
- The commuted-trace augmentation makes the first token a coin flip between two valid orders (p ~ 0.45 at the start
  of every hard trace), so its near-miss counts are not comparable; its accuracy is worse (657).
- More adapter capacity does not help.
- chunk3ns is the only arm with no slip and the lowest NLL, but more mild near-misses (25 vs 17 at p < 0.99): a lean,
  not proof. Next (`finals_ns.sh`): chunk3ns on fold 1 (chunk3: 360/360 + 299/300), and on all train for seeds 0 and 1,
  with GRPO T = 1.5 from seed 0.

**Raised-temperature view of the arms** (margins.py: expected number of the 660 fold0 + val reference traces
sampled exactly, a smooth version of accuracy): T = 1: c3 657.3, c3ns 657.9, a4m1 656.7, c4 656.2. T = 1.5:
635.0, 638.3, 638.7, 634.2. No format is clearly more robust (at T = 2 chunk3ns gains only because it has no space
tokens to get wrong). Every variant sits at the same slip floor: ~0.3-0.5% of questions.

**Retry data** (`retry_f0.sh`): if slips are a floor, teach the model to catch them. In the spirit of "Physics of
Language Models 2.2" (Ye et al. 2024, learning from mistakes): besides each clean trace, a copy of each train
question's trace where one value right after an `=` is slipped (one digit one off; the first digit half the time),
followed by ` redo <step>=<right value>` and the rest of the trace (`chunk3nsr` prompt, which allows ` redo`). The
slipped part is in the prompt, so there is no loss on it: the model learns to notice and redo, never to slip. Clean
outputs cost no extra tokens; a redo costs ~12 (worst retry trace 110 tokens). Measured by greedy accuracy and by
sampled accuracy at T = 1.5 on fold 0 (8 per question), against chunk3ns.

### Dec 9 night: chunk3ns finals (Colab), then the VM died

`finals_ns.sh` finished phase 1 before the Colab VM was released mid-GRPO (no outputs fetched; the numbers below are
from the job log). `retry_f0.sh` had just started its arms. Both were re-queued on NYU HPC, one GPU job per arm
(`scripts/hpc/jobs.txt`: `h_retry_r1`, `h_retry_r2`, `h_samp_c3ns`, `h_ns_s0`, `h_ns_s2`, `h_rt1_s0`).

| Model (chunk3ns) | Held-out | Validation | Notes |
|---|---|---|---|
| Fold-1 arm (train without fold 1) | fold1 358/360 | 298/300 | chunk3 scored 360/360 + 299/300 here |
| All train, seed 0 | | **300/300** | 5 near-misses at p < 0.9, none below 0.5 |
| All train, seed 1 | | 296/300 | misses include two easy questions (`46 + 83`, `85 + 94`) |

- Over folds 0 and 1, chunk3ns and chunk3 are tied (1018/1020 each): the format change is neutral.
- Seed variance on val is 4 questions for the same recipe (300 vs 296), the same size as every format effect we
  measured. Validation alone cannot rank recipes; it can only reject bad seeds.

### Dec 10: rev traces (sums written ones digit first) win the held-out arms

**Why.** Every held-out greedy miss of the chunk styles (66 misses across all runs, `misses.py` in the scratchpad)
was a carry decided at a column sum of 9 or 10 while writing digits most-significant first: `630+72=602`,
`270+27=397`, `53+6+0=69`, `56+4+0=50`, `11+87=108`, `46+83=1[3]`. The same questions fail across seeds and
formats (`67 * 89 - 98` in five runs): a systematic weakness, not noise.

**rev** (`scripts/make_traces.py rev`, prompt `rev`): each sum or difference is written reversed after `r`, ones
digit first, then as the number, which the next step and FINAL use. Each written digit then needs only its own
column and the carry just written. `78*9=630+72=r207=702`, `7020+546=r6657=7566`, `7566-68=r8947=7498`. Worst
NN * NN - NN trace 85 tokens (chunk3ns 96). A two-digit number times a digit is always tens part + ones part, also
when the ones part is 0 (chunk3 had a rare branch there, one of its fold-1 misses).

**Arms** (Colab A100, seed 0, 12 epochs, all_r1, held-out fold + validation; `colab_arms.sh`):

| Arm | Held-out greedy | Val greedy | NLL (fold / val) | Questions with p<0.99 | Flips | T=1 expected correct |
|---|---|---|---|---|---|---|
| **rev, fold 0** | **360/360** | **300/300** | 0.46 / 0.47 | 4 + 8 | 0 | 659.1 / 660 |
| **rev, fold 1** | **360/360** | **300/300** | 0.40 / 0.10 | 2 + 1 | 0 | 659.5 / 660 |
| chunk3ns, fold 0 | 360/360 | 300/300 | 0.91 / 1.49 | 10 + 15 | 0 | 657.9 / 660 |
| chunk3ns, fold 1 | 358/360 | 298/300 | | | | |
| retry r1 (chunk3nsr), fold 0 | 358/360 | 300/300 | 6.15 / 4.79 | 10 + 17 | 2 + 2 | 653.7 / 660 |

Lowest reference-token probability in any rev question: 0.75 (`7830+87=r719[7]`).

**Hot sampling (T = 1.5, 8 per fold question).** Most "failures" are correct traces that never stop: at T = 1.5 the
model samples junk vocabulary after `FINAL: <right answer>`, which greedy decoding never does. Counting only the
arithmetic (first FINAL value), and splitting wrong digits from junk tokens:

| fold 0 | wrong of 2880 | wrong digits | junk tokens |
|---|---|---|---|
| rev | 40 | **14** | 26 |
| chunk3ns | 27 | 21 | 6 |
| retry r1 | 60 | 24 | 36 |

(rev fold 1: 17 wrong, 7 wrong digits.) rev lets more junk through mid-trace at T = 1.5 (after `=r` the pretrained
prior is weaker), but makes fewer arithmetic errors, and every measure that bears on greedy decoding favours it.
The raw T = 1.5 pass@1 is dominated by the junk artefact and is not a useful selection metric.

**Retry data loses**: more slips, two flips, 358/360; the model learns that slips happen. Dropped.

Next: rev finals (seeds 0 and 1, then GRPO T = 1.5) on Colab; rev out-of-fold on folds 2-4 and a seed-1 replication on
HPC.

**rev finals, SFT on all train** (Colab A100, `finals_style.sh rev sft rev`, 12 epochs, all_r1, 549,888 params):

| Model | Val greedy | Val NLL | Val questions with p<0.99 | T=1 expected correct | Hot-sampling arithmetic errors (2400) |
|---|---|---|---|---|---|
| rev seed 0 | 300/300 | 0.35 | 5 | 299.67 | 26 |
| **rev seed 1** | **300/300** | **0.04** | **0** | **299.96** | 22 |
| chunk3 seed 0 (c3e12_s0) | 299/300 | 2.15 | 9 | | |
| chunk3 seed 0 + GRPO T=1.5 | 299/300 | 3.50 | 5 | 298.45 | |

Test-prediction disagreement between models (rows of 600; model outputs compared with each other, no test answers
computed): rev s0 vs rev s1: **1**. chunk3 seeds: 5-7. Each model's misses fall on different questions, so the
disagreement between two seeds bounds their error rate; rev's dropped from ~3 per model to under 1.
All CSVs: 600 rows, ids in sample order, integer answers.

GRPO T = 1.5 from rev seed 1 is running (`finals_style.sh rev grpo 1`).

**rev seed 1 + GRPO T = 1.5** (`runs/rev_s1_g15_out/grpo`, Colab A100 bf16, 168 steps, 22 min): the submission
candidate.
- Val 300/300; strict format 300/300, parser disagreements 0, truncated 0, max 85 tokens.
- Val margins: NLL 0.023 (SFT 0.041), no question with a reference token below p = 0.99; expected correct at
  T = 1 / 1.5 / 2: 299.98 / 298.0 / 224.4 (SFT 299.96 / 294.1 / 140.7; chunk3 + GRPO 298.45 / 296.4 / 231.8).
- Hot sampling on val (T = 1.5, 8 per question), arithmetic errors: 5 of 2400 (SFT 22). GRPO at T = 1.5 also removed
  the junk-after-FINAL artefact (raw pass@1 0.9975).
- Test CSV identical to its SFT parent's; 1 row differs from rev seed 0, 5 from c3e12_s0 + GRPO.
GRPO from rev seed 0 is running as a second candidate.

**rev seed 0 + GRPO T = 1.5** (`runs/rev_s0_g15_out/grpo`): val 300/300 (format clean, max 85 tokens), NLL 0.455,
2 questions below p = 0.9 (`7470+664=r431[8]` 0.78, `4148-36=r2[1]` 0.84), hot-sampling arithmetic errors 8 of
2400. Test CSV differs from its SFT parent in 2 rows, from rev seed 1 + GRPO in 3, from c3e12_s0 + GRPO in 4.
Seed 1 is the stronger model on every measure; seed 0 + GRPO is the second candidate. Colab VM shut down
(18.6 units left).

**Submitted (user's OK, Dec 10 01:56 ET):** rev seed 1 + GRPO T = 1.5 (`runs/rev_s1_g15_out/grpo/submission.csv`,
ref 59639961): public **0.98888 (178/180)**. Earlier best: ckpt-125 0.96111 (173/180). Two public misses are more
than the held-out record predicts (0 in 1320 held-out + 300 val: P(>= 2 of 180) is ~1-6% for error rates of
0.1-0.23%). The test questions match train/val (same templates and operand ranges). Next: the model's own
confidence on its test completions (no labels), to see whether test has low-confidence questions val does not.

## Dec 10 (midday): where rev still wavers, and style revc

**Diagnosis without labels** (model outputs only; no test answer computed):
- The rev models (seeds 0 and 1, SFT and + GRPO) disagree on 3 test rows, all `NN * NN - NN`, each by one digit.
- In both GRPO models' greedy traces of those rows, the low-confidence tokens are all in two step types:
  - chained carries in the 4-digit + 3-digit sum: seed 1 `7650+765=r52[4]` p = 0.90; seed 0 `7650+680=r037[7]`
    p = 0.79;
  - chained borrows in the final difference: `2125-29=r69[1]` p = 0.95 (seed 1) vs `r69[0]` p = 0.68 (seed 0).
- Labelled held-out near-misses are of the same kind: `3920+441=r163[4]`, `7830+87=r719[7]` (the carry into a
  column whose shorter operand has run out), `7470+664=r431[8]`, `4148-36=r2[1]`.
- No candidate ever predicted a negative test answer.
- In rev the carry into a column is never written: the model infers it from the previous column. That inference is
  where it wavers.

**Hot-sampling errors, re-scored** (`scripts/compare_arms.py`, re-created from the lost scratch script):
- T = 1.5 samples now fall into three groups:
  - wrong digits in a clean trace;
  - a noise token inside the trace (`160+forty`, `r24_genre`, `ICIAL: 111`), which greedy never produces;
  - junk after a right FINAL.
- Wrong digits on clean traces, with the first wrong step:

  | Arm | Wrong digits | First wrong step |
  |---|---|---|
  | rev fold 0 | 17 / 2880 | add 4+3: 3, add 4+2: 3, copy: 3, add 3+2: 2, mul part: 2, ... |
  | rev fold 1 | 6 / 2880 | sub 4-2: 3, add 4+3: 3 |
  | rev s1 + GRPO val | 2 / 2400 | |
  | rev s0 + GRPO val | 6 / 2400 | |

- The earlier counts (14 and 7) used a looser rule.
- The multi-digit sums and differences dominate.

**Style revc** (`scripts/make_traces.py` `rev(pairs=True)`, `PROMPTS["revc"]`):
- Each sum or difference is written ones column first as column pairs after `c`: the carry or borrow the column
  passes on, then its digit. The number follows.
  - Example: `78*9=630+72=c021007=702`, then `7020+546=c06060507=7566` and `7566-68=c18190407=7498`.
- The carry into every column is the digit written just before it.
- All 1800 train traces were checked against the labels. The longest is 99 tokens (mean 90 for `NN * NN - NN`;
  rev: 85 and 77.8).
- Held-out arms on Colab (`scripts/pipelines/colab_revc.sh`):
  - revc on folds 0 and 1, seed 0;
  - rev seed 1 on fold 0, as the seed-variance control.

**Confidence pass of the submitted model** (`scripts/self_conf.py`, Mac MPS; model outputs only):
- The Mac's greedy decode matches the submitted CSV on 600/600 rows.
- Test: 1 question with a token below p = 0.9 and 2 below 0.99:
  - `7650+765=r5[2]` p = 0.896 (runner-up 1);
  - `2125-29=r69[1]` p = 0.949 (runner-up 0).
  - Both are the rows the seeds disagree on, at the carry and borrow steps revc targets.
- Below 0.999: test 5 of 600, val 3 of 300, so test is no harder than val. Val has nothing below 0.99.
- No reversal or FINAL inconsistencies on either split.
- Diagnosis only, never selection.

**HPC results (overnight):**
- rev seed 0 + GRPO T = 1.5 (`runs/final/rev_s0` on HPC; a different run from Colab's rev_s0_g15):
  - val 300/300, NLL 0.08, 1 question below p = 0.99;
  - its test CSV differs from rev s1 + GRPO in 2 rows and from Colab rev s0 + GRPO in 1, all among the same 3
    disputed rows.
- rev seed 1 on fold 0: 360/360 and val 300/300, NLL 0.34 / 0.28. Its near-misses are differences ending in zero,
  e.g. `29-19=r0[1]` p = 0.86.
- chunk3ns finals (seeds 0 and 2, + GRPO): val 297–299/300, NLL 9.7–20. This confirms rev.
- Submitted to HPC: revc fold arms 2–4, and revc finals seeds 0 and 1 (SFT + GRPO T = 1.5).
- Colab gave no GPU at 18:00 UTC: A100, G4 and L4 each hung at session creation. The CLI was upgraded from 0.7.5
  to 0.8.1 and startup retried.

**Dec 10 afternoon: no cloud GPU, so the Mac runs one arm**
- Colab: 7 of 10 startup retries failed between 13:14 and 14:59 ET. The balance fell from 17.78 to 17.33 units,
  though no session ever started.
- NYU HPC: all 8 A100 jobs are still cycling through node boot failures. Every job is given a node, but no job
  script has started and none has written a slurm log.
- Mac (M5, 16 GB, MPS) runs revc seed 0 on fold 0 → `runs/arms_out/f0_revc_mac`:
  - bf16, batch 8 × grad-accum 2 (= 16, as on GPU);
  - 13.5 s per step, about 4 h for 12 epochs;
  - fp32 would take 17.9 s per step.
- Colab arms changed to revc seed 0 on fold 1, and revc seed 1 on folds 0 and 1. The rev seed-1 fold-0 control
  already ran on HPC.
- rev seed 1, fold 0 (HPC), hot sampling: wrong digits 15, noise 20, junk 39. The 15 by first wrong step:
  - sub 2-2: 5 (`29-19=r0` 5 times);
  - sub 4-2: 4; add 3+2: 2; mul part, add 3+1, add 4+4 and copy: 1 each.
  - So rev's seed variance on fold 0 is small: 15 vs 17 wrong digits. revc must come in under about 15.

**Dec 10 evening: HPC is back, and revc loses**
- The A100 nodes started booting around 20:20 ET. Every queued job then ran, except h_rev_f4, which vanished from
  the queue without a log and was resubmitted.
- The Mac arm was stopped at step 415 of 1080: 14 GB in use, 13.5 GB of swap, and 30–100 s per step instead of the
  benchmark's 13.5. Nothing from it is used.
- Colab stayed down all day (attempts 1–20 all failed). The retry loop is stopped; the balance is still 17.33.

| arm (seed 0) | fold greedy | val greedy | fold NLL / q p<0.99 | val NLL / q p<0.99 |
|---|---|---|---|---|
| rev fold 2 | 359/360 | 299/300 | 1.88 / 5 | 2.75 / 5 |
| rev fold 3 | 360/360 | 300/300 | 0.11 / 0 | 0.20 / 3 |
| revc fold 3 | 357/360 | 298/300 | 10.25 / 19 | ? |
| revc fold 4 | 357/360 | 300/300 | 15.87 / 12 | 11.24 / 9 |

| final, val | SFT | + GRPO T = 1.5 |
|---|---|---|
| revc seed 0 | 298/300, NLL 16.4 | 298/300, NLL 11.6 |
| revc seed 1 | 300/300, NLL 0.83, 8 below p = 0.99 | — |

- revc fails at the step it was meant to fix: the borrow it must write *before* each subtraction digit.
  - Examples: `5247-45=c02[0]` p = 0.001; `3290-90=c00[0]` p = 0.002; `2821-22=c[1]` p = 0.20.
  - Making the borrow explicit means deciding it before the digit; rev only has to read it off the digit just written.
- **Decision: keep rev; revc is dropped.**
- rev is not perfect either. Fold 2 gave 359/360 and val 299/300; the misses are again a 4+3 carry
  (`3430+392=r22[8]`) and differences ending in zero.
- So the plan's fallback is now running: GRPO T = 1.5 from the rev SFT adapters with NN*NN-NN at 5× (half of all
  prompts), then val sampling at T = 1.5.
  - h_rev_s1_os5 starts from the submitted model's SFT adapter, uploaded as runs/init/rev_s1_sft.
  - h_rev_s0_os5 starts from the HPC rev seed 0 SFT adapter.
  - h_rev_f4 is resubmitted for the out-of-fold record.

**Dec 11 (night): the oversampled GRPO finals (`NN*NN-NN` at 5×, T = 1.5, 3 epochs over 3000 prompts, ~40 min on
an A100)**

| model | val | NLL | q p<0.9 / 0.99 | T = 1.5 (2400 samples): wrong digits / noise / junk |
|---|---|---|---|---|
| rev s1 + GRPO (submitted, public 0.98888) | 300/300 | 0.023 | 0 / 0 | 2 / 3 / 3 |
| rev s1 + GRPO os5 (`rev_s1_os5`) | 300/300 | 0.019 | 0 / 0 | 1 / 2 / 2 |
| rev s0 + GRPO os5 (`rev_s0_os5`) | 300/300 | 0.014 | 0 / 0 | 0 / 1 / 4 |

- Both new finals:
  - strict format 300/300, no parser disagreements, nothing truncated, at most 85 tokens;
  - test CSVs of 600 integer rows (CRLF, like the submitted one).
- Test, comparing model outputs only (a variance check, not a selection rule):
  - `rev_s0_os5` differs from the submitted CSV on 2 rows. These are 0346 and 0529, the two rows whose submitted
    trace had a token below p = 0.99.
  - `rev_s1_os5` differs on 3 rows: 0346, plus 0097 and 0278, where every other model agrees.
  - `rev_s0_os5` and the HPC `rev_s0` + GRPO (`s0g`) differ on 1 row (0170).
- Both CSVs were rebuilt on the Mac from the submitted CSV plus the differing rows; their SHA-256 matches the HPC files.
  Saved as `runs/rev_s{1,0}_os5_out/grpo/submission.csv`.
- The val counts (0–2 wrong digits) are too small to rank the models, so h_samp64_a/b sample each of the 4 finals at
  n = 64 (19,200 samples each) on val. `samp15.sh` gained `BATCH`.

**Dec 11 (early morning): val sampling at n = 64 ranks the four rev finals (19,200 samples each, T = 1.5)**

| model | wrong digits (questions) | noise | junk |
|---|---|---|---|
| rev s0 + GRPO os5 (`rev_s0_os5`) | **4 (4)** | **7** | 20 |
| rev s1 + GRPO os5 (`rev_s1_os5`) | 8 (6) | 12 | 23 |
| rev s1 + GRPO (submitted) | 19 (16) | 23 | 25 |
| rev s0 + GRPO (HPC) | 22 (14) | 21 | 34 |

- Oversampling NN*NN-NN in GRPO cut wrong digits 2–5× and noise tokens 2–3× for both seeds.
- `rev_s0_os5` has no NN*NN-NN error at all. Its 4 are a 2-digit subtraction (`70-68=r0`), `93-93`, a
  mul-part copy (`44*8=320+30`) and a sign slip (`53-13+r6`).
- `rev_s1_os5`'s 8 include 5 at NN*NN-NN (3 the same question), mostly a 4+3 sum or the final subtraction.
- `rev_s0_os5` ranks first on every held-out metric:
  - val 300/300, NLL 0.014 (lowest), 0 questions below p = 0.99;
  - fewest wrong digits and noise tokens.
  - It is the submission candidate.
- rev fold 4 (seed 0 SFT): 360/360 on the fold, 299/300 val, NLL 0.31.
- Out-of-fold rev seed-0 SFT on all 1800 train questions: folds 0, 1, 3, 4 at 360/360, fold 2 at 359/360, so
  1799/1800.
- Both new CSVs passed `scripts/submit.sh`'s checks. Kaggle allows 5 submissions today.
- **Submitted `rev_s0_os5` (ref 59690601, Dec 11): public 1.00000 (180/180)**, up from 0.98888 (178/180). The two
  test rows it changed from the previous submission (0346, 0529) are both in the public split, and both were public
  misses before.
- **Submitted `rev_s1_os5` (ref 59690706, Dec 11): public 0.98888 (178/180).** It differs from `rev_s0_os5` (180/180)
  on 3 test rows (0097, 0278, 0529), so 2 of them are public rows that `rev_s1_os5` gets wrong.
  - It still has the old wrong answer on 0529.
  - So at most 1 row is left where the two models disagree on private.
  - Kaggle scores the better of the two final picks, so adding `rev_s1_os5` can only help on private. The old
    submission makes the same private predictions as `rev_s0_os5`.
  - Recommended finals: `rev_s0_os5` + `rev_s1_os5`.

**Dec 11 (morning): toward a recipe that holds up on private and on a fresh hidden set**
- Test matches train: the same 6 templates (100 test rows each), and every test operand within the train ranges.
  Checked on operands only, no answers.
- The os5 recipe has no out-of-fold record yet (its finals train on all of train; val is at ceiling). So
  `scripts/pipelines/grpo_recipe.sh` runs each recipe from the seed-0 rev SFT adapter of every fold, scored the same
  way: greedy on fold + val, margins, n = 64 sampling on the fold. Jobs h_gA_f0–4 and h_gB_f0–4 (73001–73010):
  - **os5**: the `rev_s0_os5` recipe.
  - **stage2**: os5, then mine train_nofoldK with the os5 model, then 1 short GRPO epoch with `--focus` ×4.
  - **focus**: mine with the SFT model, then os5 plus `--focus` ×4.
  - Mining: n = 16 at T = 1.5 on train questions only. A sample fails only if its first FINAL is wrong.
  - Plus the SFT adapter's own n = 64 sampling, as the GRPO baseline for the report.
- `compare_arms.py` now prints per-recipe totals over the folds.
- **Decision rule:** a recipe replaces os5 only with out-of-fold greedy misses ≤ os5's, and ≥ 30% fewer wrong digits
  at n = 64 with no more noise.
- The trace-matching reward (`--reward trace --reference`) is implemented and unit-checked, but GATED: not run until
  the TA approves it.
- HPC limits:
  - each user has an 18,000 GPU-minute quota (13,788 used);
  - Slurm reserves each job's full 8 h limit, so jobs 9–10 waited (`AssocGrpGRESMinutes`). `resubmit.sh` now
    takes `TIME=`.
  - At 07:45 UTC every node boot failed again and Slurm requeued the jobs.

**Dec 11 (afternoon): 5-fold recipe comparison results** (`runs/cmp_recipes.txt` on HPC)

Totals over the 5 held-out folds: 1,800 questions; for sampling, 115,200 samples at n = 64, T = 1.5.

| recipe | greedy misses | q p<0.99 | wrong digits | noise | junk after right FINAL |
|---|---|---|---|---|---|
| SFT only (rev, seed 0) | 1/1800 (earlier run) | – | 640 | 544 | 2224 |
| os5 (current finals) | 1/1800 | 9 | 186 | 71 | 268 |
| stage2 (os5 + 1 mined epoch) | 1/1800 | 8 | 202 | 70 | 212 |
| focus (mined ×4 + os5) | 1/1800 | 7 | 166 | 33 | 164 |

- **Decision rule not met; os5 stays.**
  - stage2 has more wrong digits: rejected.
  - focus has 11% fewer wrong digits (the rule needs 30%), but half the noise and 39% less junk. As robust or
    more so, but not a clear win.
  - Per-fold wrong digits vary a lot (focus 9 to 52, os5 13 to 62).
- **GRPO vs SFT out of fold (for the report):** the same greedy accuracy, but at T = 1.5:
  - 71% fewer wrong digits;
  - 87% fewer noise tokens;
  - 88% less junk.
  - GRPO widens the margins on unseen questions; it does not just fit train.
- **Train vs held-out error rates match:** os5 mining gave ~0.1% wrong first FINAL on train, and a similar rate on
  val. No sign of overfitting.
- **All-train finals (val 300/300 each; n = 64 val sampling: wrong / noise / junk; val NLL):**
  - rev_s0_os5: 4 / 7 / 20, NLL 0.014.
  - rev_s1_os5: 8 / 12 / 23, NLL 0.019.
  - rev_s0_focus: 7 / 6 / 18, NLL 0.010.
  - rev_s1_focus: 9 / 6 / 25, NLL 0.008.
  - rev_s1_os5_s2: 10 / 16 / 20, NLL 0.024.
  - h_fin_s0_s2 vanished from the queue; it was cancelled after stage2 lost.
- **Test CSVs (model outputs compared, no answers computed):**
  - rev_s0_focus is byte-identical to rev_s0_os5 (SHA f682ed87…).
  - rev_s1_focus differs from rev_s0_os5 in 2 rows, and from rev_s1_os5 in 3.
  - Rebuilt locally as `runs/rev_s1_focus_out/submission.csv`; SHA matches HPC (f29fa32b…).
- The trace reward is still gated on the TA.
- **Submitted rev_s1_focus** (user OK, Dec 11): ref 59708785, **public 0.99444 (179/180)**.
  - Test rows that differ from rev_s0_os5 (outputs compared only):
    - rev_s1_os5: 0097, 0278, 0529;
    - rev_s1_focus: 0362, 0529 (both seed-1 models give the same value on 0529).
  - rev_s0_os5 is 180/180 public, so every public row where they differ is a miss for the seed-1 model.
  - Each seed-1 model therefore differs from rev_s0_os5 on exactly one private row: 0529 for both, if 0529 is
    private.
  - Recommended finals: **rev_s0_os5 (59690601) + rev_s1_focus (59708785)**. rev_s1_focus has the better public
    score, val noise, val NLL, and out-of-fold recipe record.

**Dec 11 (evening): trace-matching reward (the TA approved it, Dec 11)**
- `--reward trace`: 1.0 if correct; 0.0 if unparseable; otherwise 0.1 + 0.6 × (characters matching the scripted
  `rev` reference trace before the first divergence ÷ reference length).
  - The references are built inside each job from the GRPO split only (`make_traces.py --style rev --split
    train_nofoldK`). Checked locally: they cover every GRPO row, and no held-out fold question is loaded.
  - Smoke test on HPC: correct 1.0, wrong last digit 0.688, junk 0.0.
- 5-fold jobs from the same SFT adapters as os5 and focus:
  - **trace** (os5 with only the reward swapped): h_gC_f0–4.
  - **tfocus** (trace + focus ×4): h_gD_f0–4.
- Speculative all-train finals: h_fin_s{0,1}_{trace,tfocus}. Jobs 73405–73418, 2 h limit.
- Same decision rule against os5: greedy misses ≤ os5's, and ≥ 30% fewer n = 64 wrong digits with no more noise.
- **Interim results** (20:00 UTC; the HPC sign-in expired). n = 64 sampling given as wrong / noise / junk; buckets
  computed in the browser with a port of `compare_arms.sampling()`, which matched fold1_os5 and s0os5 exactly.
  - trace fold 0: 360/360, 42 / 15 / 47 (os5: 360/360, 42 / 8 / 43).
  - trace fold 1: 360/360, 38 / 15 / 48 (os5: 359/360, 46 / 23 / 39). This is the first recipe to get the fold-1
    question every other model missed.
  - tfocus fold 1: 360/360, 37 / 6 / 27 (focus: 359/360, 42 / 6 / 24).
  - rev_s0_trace (all train): val 300/300, NLL 0.0145, 7 / 8 / 40.
  - rev_s0_tfocus (all train): val 300/300, NLL 0.115 (one low-margin question), 13 / 2 / 25.
  - Both all-train models give test predictions identical to rev_s0_os5's.
  - Still to come: trace folds 2–4, tfocus folds 0 and 2–4, and the seed-1 finals.
- **More results** (21:08 UTC; sign-in expired again; wrong / noise / junk):
  - trace fold 2: 360/360, 58 / 18 / 56.
  - trace fold 4: 360/360, 36 / 13 / 74.
  - tfocus fold 0: 360/360, 12 / 4 / 34.
  - tfocus fold 2: 360/360, 56 / 9 / 44.
  - tfocus fold 3: 360/360, 13 / 9 / 24.
  - Four jobs vanished after node boot failures and were resubmitted (73753–73756).
- **Trace reward: no recipe can pass the rule.**
  - trace, folds 0, 1, 2, 4: 174 wrong digits against os5's 173 on the same folds. It cannot reach −30%.
  - tfocus, folds 0–3: 118 against os5's 124 (−5%). It would need ≤ 12 wrong digits on fold 4 (os5 62, focus 52).
  - What it does gain: greedy 360/360 on every trace and tfocus fold so far, including the fold-1 question every
    earlier recipe missed. That is one question: weak evidence.
  - The finals stay rev_s0_os5 + rev_s1_focus. Still running: trace fold 3, tfocus fold 4, and the seed-1 finals
    (for the report).
- **Final trace-reward numbers** (Dec 12, 03:00 UTC):
  - tfocus fold 4: 360/360, 34 / 4 / 45.
  - rev_s1_trace (all train): val 300/300, NLL 0.0148, 5 / 13 / 41. Its test predictions differ from rev_s0_os5's on
    0346 and 0529.

  5-fold totals (1,800 questions; n = 64 sampling):

  | recipe | greedy misses | q p<0.99 | wrong digits | noise | junk |
  |---|---|---|---|---|---|
  | os5 | 1 | 9 | 186 | 71 | 268 |
  | focus | 1 | 7 | 166 | 33 | 164 |
  | tfocus | **0** | 9 | **152** | 32 | 174 |
  | trace (folds 0, 1, 2, 4) | 0/1440 | 7 | 174 (os5 173 on the same folds) | 61 | 225 |

  - tfocus is the best recipe overall: −18% wrong digits, −55% noise and −35% junk against os5, and no greedy miss.
    It still misses the 30% bar on wrong digits.
  - h_gC_f3 and h_fin_s1_tfocus vanished again; resubmitted.
- **rev_s1_tfocus** (all train, seed 1, Dec 12): val 300/300, NLL 0.0120, q p<0.99 0. n = 64 sampling: 8 wrong digits
  / 1 noise / 14 junk.
  - Its test predictions differ from rev_s0_os5's only on 0529, and from rev_s1_focus's only on 0362 (outputs
    compared, no answers computed).
  - rev_s1_focus differs from rev_s0_os5 on {0362, 0529} and scored 179/180 public. So exactly one of those two
    rows is public.
  - Either way, rev_s1_tfocus's private predictions match rev_s0_os5's (if 0529 is public) or rev_s1_focus's (if
    0529 is private).
  - So it cannot beat rev_s1_focus as the second pick. Not submitted; the finals stay 59690601 + 59708785.
  - Dec 12 update: the TA confirmed on Slack that a short Python program may write SFT data from the train set
    (no test leakage). That is what `scripts/make_traces.py` already does; new labeled problems stay prohibited
    (rule 3).
  - Submitted anyway (Dec 12, user's OK) to check for a second 1.00000: **59787096, public 0.99444** (179/180).
    So 0529 is public and 0362 is private. rev_s1_tfocus's private predictions equal rev_s0_os5's, so it adds no
    hedge. rev_s1_focus differs from rev_s0_os5 on one private row (0362) and stays the second pick.
  - Seed 0 was right on every public row where a seed-1 model disagreed with it.
- h_gC_f3 (trace fold 3) vanished for the third time after node boot failures. The trace table stays at 4 folds.
