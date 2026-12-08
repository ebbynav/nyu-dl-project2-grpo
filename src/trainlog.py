"""Training logs: every Trainer log entry is appended to runs/<run>/log.jsonl (reward curves for the report)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import TrainerCallback


def gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return "cpu"


class JsonlLogger(TrainerCallback):
    def __init__(self, path: Path):
        self.path = Path(path)
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": state.epoch,
                                    "elapsed": round(time.time() - self.t0, 1), **logs}) + "\n")
