# Arithmetic reasoning with LoRA and GRPO (NYU Deep Learning F26, Project 2)

Team **Survey Corps**: Abhinav Sivakumar, Vedant Pradhan, Dhanushkumar Jayakumar Vasuki.
Kaggle competition: `nyu-dl-f26-project-2`.

We adapt **Qwen2.5-0.5B-Instruct** to integer arithmetic with a **LoRA** adapter (549,888 trainable parameters; the
limit is 1,000,000 and the base weights stay frozen). The adapter is first fine-tuned on scripted solutions (SFT) and
then trained with **GRPO**. The final model scores **300/300 on validation, 1.00000 public and 1.00000 private** on
Kaggle.

**Inference rules (the same for every number reported here):**
- One greedy completion per question, at most 128 new tokens.
- One fixed prompt and a fixed parser.
- The response ends with a line `FINAL: <integer>`.
- No sampling, reranking, ensembling or arithmetic outside the model.

## Final submission files

| File | What it is |
|---|---|
| [`final/submission.csv`](final/submission.csv) | The final Kaggle submission (`rev_s0_os5`, submitted Dec 11): 600 test rows. SHA-256 `f682ed87f9957045d33713eb587d140d400f0a9da431f89ac6d7c23b7adcb628` |
| [`final/adapter/`](final/adapter) | The final LoRA adapter: PEFT `adapter_config.json` + `adapter_model.safetensors` (2.2 MB, 549,888 float32 parameters), and `run_config.json` with the prompt name and every training argument. It was copied from the NYU HPC run whose own `submission.csv` has the SHA-256 above |
| [`src/infer.py`](src/infer.py) | The exact inference script, used for every submission and every validation number |
| [`notebooks/final_model.ipynb`](notebooks/final_model.ipynb) | Executed notebook: trainable parameters, validation accuracy (overall and by difficulty), example outputs, training curves, and the test predictions regenerated and compared with `final/submission.csv` |

Predict with the final adapter:

```bash
python -m src.infer --adapter final/adapter --split validation --out runs/check/eval_validation   # prints accuracy by difficulty
python -m src.infer --adapter final/adapter --split test --out runs/check/submission.csv
```

## Results

Greedy validation accuracy (300 questions, 100 per difficulty) and Kaggle scores:

| Model | Validation | Easy | Medium | Hard | Public | Private | Trainable params | Training |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen base model, `decomp` prompt | 221/300 | 83% | 54% | 84% | - | - | 0 | - |
| Supplied starter GRPO baseline, unchanged (starter prompt; `vedant/01_baseline (1).ipynb`) | 141/300 | 96% | 43% | 2% | 0.467 | 0.469 | 540,672 | 5 min, T4 |
| Starter GRPO baseline, our rerun (`basic` prompt, KL 0.04) | 224/300 | 100% | 69% | 55% | - | - | 540,672 | 12 min, L4 |
| SFT only (`rev`, seed 0) | 300/300 | 100% | 100% | 100% | - | - | 549,888 | 9 min, A100 |
| **Final: `rev` SFT + GRPO `os5` (seed 0)** | **300/300** | **100%** | **100%** | **100%** | **1.000** | **1.000** | **549,888** | **9 + 40 min, A100** |

With the starter prompt the frozen model scores 140/300, so the unchanged starter GRPO run added one question.

- **Second final pick:** `rev_s1_focus`, seed 1 with focus weighting. Validation 300/300, public 0.994, private
  0.998.
- **Ranking:** five of the 75 teams, ours included, scored 1.00000 on the private leaderboard.
- **More results:** the report has the full submission list and the controlled comparisons (LoRA placement, SFT
  format, GRPO temperature, oversampling, reward weight). Every run, with its numbers, is in
  [`notes/experiment_log.md`](notes/experiment_log.md).

## Final recipe

| Setting | Value |
|---|---|
| Model and adapter | Qwen2.5-0.5B-Instruct, frozen. LoRA preset `all_r1`: rank 1 on q, k, v, o, gate, up and down projections, alpha 32, no dropout. 549,888 trainable parameters |
| Prompt | `rev` (`src/prompts.py`): one step per line, no spaces, with four worked examples in the SFT format. Each sum or difference is written ones digit first after `r`, then as the number |
| SFT data | One scripted `rev` solution for each of the 1,800 train questions, checked against its label (`scripts/make_traces.py --style rev`) |
| SFT | 12 epochs, learning rate 2e-4, batch 16, seed 0 (`src/sft.py`) |
| GRPO | TRL `GRPOTrainer` with vLLM generation (`src/grpo.py`). Dr. GRPO loss, no KL term (beta 0), no reward scaling. 8 samples per prompt, 32 prompts per step, temperature 1.5, 128 tokens. Learning rate 2e-5, cosine decay, 3% warm-up, seed 0. 3 epochs over 3,000 prompts (`NN * NN - NN` questions repeated 5 times), about 280 steps |
| Reward | `src/rewards.py`, `partial`, weight 0.3. 1 if correct; 0 if there is no parseable `FINAL` line; otherwise 0.1 + 0.3 × max(0, 1 − abs(prediction − answer) / (0.1 × max(abs(answer), 10))) |
| Hardware | One NVIDIA A100 40 GB on NYU HPC: SFT about 9 min, GRPO about 40 min |

An example of the `rev` format, for `57 * 86 - 48`:

```
57*8=400+56=r654=456
57*6=300+42=r243=342
4560+342=r2094=4902
4902-48=r4584=4854
FINAL: 4854
```

## Setup

Python 3.12. Pinned versions are in `requirements.txt`, plus `requirements-gpu.txt` for vLLM on CUDA.

```bash
# Mac or CPU (inference, evaluation)
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
# CUDA training: vLLM first, so it brings the torch build it was compiled against
pip install -r requirements-gpu.txt && pip install -r requirements.txt

# data (needs the Kaggle CLI and a joined competition)
kaggle competitions download nyu-dl-f26-project-2 -p data && unzip data/*.zip -d data
```

| Split | Questions | Use |
|---|---:|---|
| train | 1,800 | the only data used for training |
| validation | 300 | evaluation and model selection only, never training |
| test | 600 | predictions only; answers are never computed |

Every question is one of six templates. Easy: `NN + NN`, `NN - NN`. Medium: `NN * N`, `NN + N * N`. Hard:
`(NN - NN) * N`, `NN * NN - NN`.

For ablations, `src/data.py` also defines:
- `train_fit` / `dev`: 50 train questions per template held out;
- `foldK` / `train_nofoldK`: five template-stratified folds of 360, for out-of-fold comparisons.

## Reproduce the final model

One command runs every step on all 1,800 train questions:
- scripted traces, then SFT, then GRPO;
- after each stage, a validation eval, the margin analysis and test predictions.

```bash
STYLE=rev SEED=0 GRPO=1 GRPO_ARGS='--temperature 1.5 --oversample NN*NN-NN=5' \
  bash scripts/pipelines/final_scripted.sh rev_s0_os5
```

The script runs these steps. Every setting not given here is a default of the script it calls (see the recipe table):

```bash
R=runs/final/rev_s0_os5
python scripts/make_traces.py --style rev --split train --out $R/traces
python -m src.sft --data $R/traces/data.jsonl --lora all_r1 --split train --epochs 12 --lr 2e-4 --seed 0 --out $R/sft
python -m src.grpo --init-adapter $R/sft/adapter --split train --use-vllm --lr-scheduler cosine --save-steps 25 \
  --seed 0 --temperature 1.5 --oversample 'NN*NN-NN=5' --out $R/grpo
python -m src.infer --adapter $R/grpo/adapter --split validation --batch-size 64 --out $R/grpo/eval_validation
python -m src.infer --adapter $R/grpo/adapter --split test --batch-size 64 --out $R/grpo/submission.csv
```

**How it actually ran.** On NYU HPC, each job runs inside the Singularity environment from
`scripts/hpc/setup_env.sh`. Submit one with `sbatch --job-name=NAME scripts/hpc/job.sbatch "COMMAND"`. The submitted
model came from two jobs in `scripts/hpc/jobs.txt` with the same settings:
- `h_rev_s0` (traces and SFT);
- `h_rev_s0_os5`, which started GRPO from that SFT adapter (`SFT_FROM=runs/final/rev_s0/sft/adapter`).

**Determinism.** Seeds are fixed (SFT, GRPO and the data order all use seed 0). vLLM sampling on a GPU is not
bit-for-bit deterministic, so a retrained model can differ slightly. The test predictions of our other `rev` GRPO
models differ from `final/submission.csv` on at most 3 of 600 rows.

Inference with the released adapter is reproducible. On an Apple-silicon Mac (MPS), `notebooks/final_model.ipynb`
regenerated all 600 submitted predictions exactly; the originals were made on an A100. It also reproduced 300/300 on
validation.

## Reproduce the comparison rows

```bash
# frozen base model
python -m src.infer --prompt decomp --split validation --out runs/base_decomp/eval_validation
# starter GRPO baseline, our rerun (basic prompt, q/v rank 8, starter reward, G = 4, 64 tokens, KL 0.04)
python -m src.grpo --prompt basic --lora qv_r8 --reward starter --num-generations 4 --max-completion-length 64 \
  --beta 0.04 --loss-type grpo --scale-rewards group --use-vllm --out runs/p1/grpo_starter
python -m src.infer --adapter runs/p1/grpo_starter/adapter --split validation --out runs/p1/grpo_starter/eval_validation
# SFT only: the sft/ stage of the final pipeline above (runs/rev_s0_os5_out/sft/)
```

## What the scripts print

[`notebooks/final_model.ipynb`](notebooks/final_model.ipynb) shows all of this executed, with its outputs saved.

- **Validation accuracy.** `src.infer` prints accuracy overall, by difficulty and by template, then format checks.
  For the final model:
  `accuracy 1.0000 (300/300)  easy 1.000  medium 1.000  hard 1.000`.
  The same numbers are saved in `eval_validation/summary.json`.
- **Trainable parameters.**
  - `src.sft` prints `trainable parameters: 549,888 (all_r1)`.
  - Each run's `run_config.json` records `trainable_params`.
  - `src/lora.py` (`check_budget`) stops a run whose adapter goes over 1,000,000 parameters or trains any
    non-LoRA weight.
  - `python -m src.lora` lists the count of every preset.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Data and splits, prompts, parser, LoRA presets with the budget check, rewards, SFT, GRPO, sampling and the inference script |
| `scripts/make_traces.py` | Scripted SFT solutions (`rev`, `chunk3` and the other formats compared) |
| `scripts/pipelines/` | One shell script per experiment. `final_scripted.sh` builds the finals; `grpo_recipe.sh` runs the GRPO recipe comparisons on the folds |
| `scripts/margins.py`, `scripts/compare_arms.py` | Held-out margins (reference-token probabilities) and the 64-sample stress test |
| `scripts/hpc/`, `scripts/colab.py` | NYU HPC (SLURM + Singularity) and Colab launchers |
| `scripts/report_figures.py`, `report/` | Report figures and the training logs they are drawn from (`report/logs/grpo_rev_s0_os5.jsonl` is the final GRPO run) |
| `final/` | The final adapter and the final submission CSV |
| `notebooks/` | `final_model.ipynb`, executed with its outputs saved |
| `notes/experiment_log.md` | Every run, with its settings and results, in order |
| `dhanush/`, `vedant/` | Teammates' own experiments, notebooks and results (`vedant/`: the unchanged starter baseline, and SFT + GRPO v1 and v2, executed on Colab) |

## Use of external code and tools

- Hugging Face Transformers, PEFT, TRL and vLLM.
- Code was written with help from AI coding assistants (Claude Code and OpenAI Codex).
