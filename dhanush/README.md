# Dhanush's Project 2 experiments

These runs measure how prompt design, GRPO reward shaping, training duration, and the GRPO seed affect integer arithmetic with Qwen2.5-0.5B-Instruct. All training used frozen base weights with LoRA and official training questions. Validation used the 300 official labeled validation rows. Kaggle submissions used the team's fixed prompt and parser for each adapter and one greedy completion per test question, capped at 128 generated tokens.

## My contribution

I compared two prompts with GRPO-only training, then tested reducing the numeric closeness reward from 0.30 to 0.15 after a shared reverse-trace SFT warm start. I evaluated four training checkpoints, repeated the 0.15 run with a second GRPO seed, and submitted three models to Kaggle.

## Results

Validation is greedy exact match. Each difficulty contains 100 questions. Times are recorded training times on NVIDIA A100-SXM4-40GB. GRPO times exclude the shared SFT warm start.

| Run | Correct | Easy | Medium | Hard | Trainable parameters | Training time | Kaggle public | Kaggle private |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen base, `decomp` | 221/300 | 83% | 54% | 84% | 0 | — | — | — |
| Frozen base, `decomp3` | 189/300 | 70% | 33% | 86% | 0 | — | — | — |
| GRPO-only, `decomp` | 286/300 | 100% | 99% | 87% | 540,672 | 33.1 s | — | — |
| GRPO-only, `decomp3` | 236/300 | 96% | 54% | 86% | 540,672 | 32.9 s | 0.78888 | 0.77857 |
| Reverse-trace SFT, seed 0 | 300/300 | 100% | 100% | 100% | 549,888 | 508.7 s | — | — |
| SFT + GRPO, weight 0.30, seed 0 | 300/300 | 100% | 100% | 100% | 549,888 | 2176.0 s | — | — |
| SFT + GRPO, weight 0.15, seed 0 | 300/300 | 100% | 100% | 100% | 549,888 | 2194.8 s | 0.99444 | 1.00000 |
| SFT + GRPO, weight 0.15, seed 1 | 300/300 | 100% | 100% | 100% | 549,888 | 2189.4 s | 0.98888 | 1.00000 |

## 1. Prompt comparison from the frozen model

[Executed notebook](project2_prompt_grpo.ipynb) · [Run artifacts](runs/prompt_grpo_30_steps)

Both arms trained for 30 GRPO steps with seed 42, rank-8 LoRA on query and value projections, group size 4, temperature 0.9, and the starter-style reward. The `decomp` prompt demonstrates splitting multiplication into tens and ones. `decomp3` also demonstrates staged addition and subtraction and uses different worked examples, so the comparison measures the effect of the whole prompt template.

GRPO improved `decomp` by 65 correct answers and `decomp3` by 47. After training, `decomp` scored 286/300 versus 236/300 for `decomp3`. Mixed-operation expressions of the form `NN + N * N` were a weakness for the submitted `decomp3` model (24%). Its test generation had one unparseable completion and used the inference script's existing fallback for that row. Only `decomp3` was submitted from this pair.

## 2. Reverse-trace SFT and reward-weight ablation

[Executed notebook](project2_reverse_trace_grpo.ipynb) · [Run artifacts](runs/reverse_sft_grpo_pw15) · [Training curves](runs/reverse_sft_grpo_pw15/training_curves.png)

The shared seed-0 SFT adapter was trained for 12 epochs at learning rate 0.0002 on traces constructed from the 1,800 official training expressions. The `rev` trace style demonstrates arithmetic steps with sums expressed ones-digit first. The `all_r1` preset adapts all seven projection types with rank 1.

Both GRPO arms started from that same SFT adapter. They ran for three epochs (279 optimizer steps), with group size 8, temperature 1.5, cosine learning-rate scheduling, and 5× weighting of the `NN * NN - NN` template. This yielded 3,000 training rows after repeating existing questions. The two arms assigned the same reward to correct and unparseable answers. For a formatted wrong answer, both assigned 0.10 plus a numerically weighted closeness bonus. The candidate reduced the maximum bonus from 0.30 to 0.15.

SFT alone, the control, and the candidate all scored 300/300. The ablation showed no measurable greedy validation gain in this run. The training figure shows shaped reward and sampled training exact match. Compare the exact-match curves directly because the shaped reward scales differ.

## 3. Checkpoint and seed comparisons

[Executed notebook](project2_checkpoints_seed1.ipynb) · [Seed-1 artifacts](runs/reverse_sft_grpo_pw15/candidate_pw15_seed1)

The 0.15 run scored 300/300 at steps 50, 150, 250, and 279, with zero unparseable or truncated completions at each checkpoint. Step 50 was the earliest checkpoint evaluated. The intermediate evaluation outputs are retained in the notebook. The downloaded archive includes the final adapter and its summary.

The seed-1 replication starts from the same seed-0 SFT adapter and changes the GRPO seed. Seeds 0 and 1 both scored 300/300 on official validation with no unparseable or truncated completions. Their public leaderboard scores differed by one answer, and both reached 1.00000 on the private split.

## Kaggle submissions

Scores are from the completed Kaggle submission history. These are Dhanush's experimental entries. The screenshot shows them unchecked in the final-selection column.

| Exact submitted CSV | Public | Private |
|---|---:|---:|
| [30-step GRPO-only, decomp3](runs/prompt_grpo_30_steps/decomp3/submission.csv) | 0.78888 | 0.77857 |
| [Reward weight 0.15, GRPO seed 0](runs/reverse_sft_grpo_pw15/candidate_pw15/submission.csv) | 0.99444 | 1.00000 |
| [Reward weight 0.15, GRPO seed 1](runs/reverse_sft_grpo_pw15/candidate_pw15_seed1/submission.csv) | 0.98888 | 1.00000 |

All three CSVs have the official 600 test IDs and integer-valued answers. The test split carries no labels. Any local test accuracy placeholder in inference metadata is unscored. The seed-1 CSV was downloaded separately after the report archive was made.

## Reproduce and inspect

Use the pinned [requirements](../requirements.txt), CUDA [requirements](../requirements-gpu.txt), and the team [environment instructions](../README.md). Obtain the official competition files and place them in `data/` at the repository root. Keep that directory local.

The executed notebooks retain their original Cloud Bursting paths and outputs. To rerun training in a fresh checkout, set `ROOT` in the setup cell to the repository root, set `ENV` to your prepared Singularity environment, and run the training cells in order. The notebooks normally write new runs under `ROOT / "runs"`. To evaluate archived adapters directly, run the commands below from the repository root in the configured GPU environment.

```bash
python -m src.infer --adapter dhanush/runs/reverse_sft_grpo_pw15/candidate_pw15/adapter \
  --split validation --batch-size 32 --out runs/recheck_pw15_validation
python -m src.infer --adapter dhanush/runs/reverse_sft_grpo_pw15/candidate_pw15_seed1/adapter \
  --split test --batch-size 32 --out runs/recheck_pw15_seed1/submission.csv
```

[Exact inference implementation](../src/infer.py) · [GRPO implementation](../src/grpo.py) · [SFT implementation](../src/sft.py) · [Trace generation](../scripts/make_traces.py)

The run folders contain adapter weights, configurations, training logs, validation summaries and completions, and available submission metadata. For intermediate-checkpoint reproduction, run the 0.15 seed-0 training recipe again with its saved checkpoint cadence. The notebooks and documentation were developed with help from OpenAI Codex. The shared training and inference implementation is credited in the team README.
