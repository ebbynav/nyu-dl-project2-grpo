"""LoRA presets for Qwen2.5-0.5B-Instruct and the 1,000,000-trainable-parameter check.

Qwen2.5-0.5B: 24 layers, hidden 896, MLP 4864, 2 KV heads x 64 = 128 for k/v.
LoRA parameters per layer for rank r: q, o: 1792r; k, v: 1024r; gate, up, down: 5760r each.
All seven projections: 22,912r per layer, 549,888r for the model.
"""
from __future__ import annotations

from peft import LoraConfig

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
LIMIT = 1_000_000
N_LAYERS = 24
PER_RANK = {"q_proj": 1792, "k_proj": 1024, "v_proj": 1024, "o_proj": 1792,
            "gate_proj": 5760, "up_proj": 5760, "down_proj": 5760}

# alpha=32 with 1/r scaling for the low-rank presets (as in "LoRA Without Regret"); the starter preset keeps alpha=2r.
PRESETS: dict[str, dict] = {
    "qv_r8": {"target_modules": ["q_proj", "v_proj"], "r": 8, "lora_alpha": 16},           # supplied starter
    "all_r1": {"target_modules": ATTN + MLP, "r": 1, "lora_alpha": 32},
    "attn_r4_mlp_r1": {"target_modules": ATTN + MLP, "r": 4, "lora_alpha": 32,
                       "rank_pattern": {m: 1 for m in MLP}},
    "mlp_r2": {"target_modules": MLP, "r": 2, "lora_alpha": 32},
    "qv_r8_mlp_r1": {"target_modules": ["q_proj", "v_proj"] + MLP, "r": 8, "lora_alpha": 32,
                     "rank_pattern": {m: 1 for m in MLP}},
}


def expected_params(preset: str) -> int:
    p = PRESETS[preset]
    ranks = {m: p.get("rank_pattern", {}).get(m, p["r"]) for m in p["target_modules"]}
    return N_LAYERS * sum(PER_RANK[m] * r for m, r in ranks.items())


def lora_config(preset: str, dropout: float = 0.0) -> LoraConfig:
    p = dict(PRESETS[preset])
    assert expected_params(preset) <= LIMIT, f"{preset}: {expected_params(preset):,} > {LIMIT:,}"
    return LoraConfig(task_type="CAUSAL_LM", bias="none", lora_dropout=dropout, **p)


def check_budget(model, limit: int = LIMIT) -> int:
    """Trainable parameters must be LoRA-only and at most `limit`. Returns the trainable count."""
    trainable = 0
    stray = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable += param.numel()
            if "lora_" not in name:
                stray.append(name)
    assert not stray, f"non-LoRA parameters are trainable: {stray[:5]}"
    assert 0 < trainable <= limit, f"trainable parameters {trainable:,} outside (0, {limit:,}]"
    return trainable


if __name__ == "__main__":
    for name in PRESETS:
        print(f"{name:16s} {expected_params(name):>9,}")
