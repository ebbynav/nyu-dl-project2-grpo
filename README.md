# Arithmetic reasoning with LoRA and GRPO (NYU Deep Learning F26, Project 2)

Kaggle competition: `nyu-dl-f26-project-2`. We adapt **Qwen2.5-0.5B-Instruct** with **LoRA** (at most 1,000,000
trainable parameters, base weights frozen) and **GRPO** to answer integer arithmetic questions.

**Inference rules:**
- One greedy completion per question, at most 128 new tokens.
- One fixed prompt and a fixed parser.
- The response ends with a line `FINAL: <integer>`.

## Data

The data comes from `kaggle competitions download nyu-dl-f26-project-2 -p data && unzip data/*.zip -d data`.

| Split | Questions | Use |
|---|---:|---|
| train | 1,800 | the only data used for training (SFT warm start and GRPO) |
| validation | 300 | evaluation and model selection only |
| test | 600 | predictions only; answers are never computed |

Every question is one of six templates:

| Difficulty | Templates |
|---|---|
| easy | `NN + NN`, `NN - NN` |
| medium | `NN * N`, `NN + N * N` |
| hard | `(NN - NN) * N`, `NN * NN - NN` |

For ablations, 50 train questions per template are held out as a `dev` set (`src/data.py`). Final models train on all 1,800.

## Method

1. **Prompt** (`src/prompts.py`): one fixed system prompt asks for one operation per line and a final `FINAL:` line, with fixed worked examples.
2. **SFT warm start (optional)** (`src/rft.py`, `src/sft.py`): rejection sampling on the model's **own** outputs.
   - We sample several completions per train question and keep those whose final answer matches the train label.
   - The LoRA adapter is then fine-tuned on them.
3. **GRPO** (`src/grpo.py`, TRL `GRPOTrainer`): rewards compare the generated answer with the train label (`src/rewards.py`).
4. **LoRA presets and the parameter check** (`src/lora.py`):

| Preset | Placement | Trainable parameters |
|---|---|---:|
| `qv_r8` | q, v rank 8 (supplied starter) | 540,672 |
| `all_r1` | all 7 projections rank 1 | 549,888 |
| `attn_r4_mlp_r1` | attention rank 4 + MLP rank 1 | 955,392 |
| `mlp_r2` | MLP rank 2 | 829,440 |

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt      # + requirements-gpu.txt on CUDA
python -m src.infer --prompt decomp --split validation --out runs/base_decomp/eval_validation   # frozen base model
python -m src.rft --prompt decomp --split train_fit --n 16 --out runs/rft_decomp
python -m src.sft --data runs/rft_decomp/data.jsonl --lora all_r1 --out runs/sft_decomp
python -m src.grpo --init-adapter runs/sft_decomp/adapter --use-vllm --out runs/grpo_decomp
python -m src.infer --adapter runs/grpo_decomp/adapter --split validation --out runs/grpo_decomp/eval_validation
python -m src.infer --adapter runs/grpo_decomp/adapter --split test --out runs/grpo_decomp/submission.csv
```

`src/infer.py` is the exact inference script for submissions and for every reported validation number.

## Results

_To be filled in: frozen base vs supplied GRPO baseline vs SFT-only vs final, overall and per-difficulty validation
accuracy, Kaggle scores, GPU and training time._

## Use of external code and tools

- Hugging Face Transformers, PEFT, TRL and vLLM.
- Code was written with help from Claude Code (Anthropic).
