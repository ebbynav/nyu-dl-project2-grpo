"""Competition data: the CSVs, expression templates, and the train/dev holdout used for ablations.

Every question is one of six templates (N = one digit):
    easy    NN + NN, NN - NN
    medium  NN * N, NN + N * N
    hard    (NN - NN) * N, NN * NN - NN
Only train answers are used for training. Validation is for evaluation and model selection only.
Test answers are never computed.
"""
from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DIFFICULTIES = ("easy", "medium", "hard")
TEMPLATES = ("NN + NN", "NN - NN", "NN * N", "NN + N * N", "(NN - NN) * N", "NN * NN - NN")


def template(expression: str) -> str:
    """'76 * 92 - 36' -> 'NN * NN - NN' (each digit becomes N)."""
    return re.sub(r"\d", "N", expression)


def load_split(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """Rows of train / validation / test: id, expression, difficulty, template, answer (int, or None for test)."""
    with open(Path(data_dir) / f"{name}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        {
            "id": r["id"],
            "expression": r["expression"],
            "difficulty": r["difficulty"],
            "template": template(r["expression"]),
            "answer": int(r["answer"]) if r.get("answer") not in (None, "") else None,
        }
        for r in rows
    ]


def train_dev_split(per_template: int = 50, seed: int = 0, data_dir: Path = DATA_DIR) -> tuple[list[dict], list[dict]]:
    """Hold out `per_template` train questions of each template as a dev set (default 6 x 50 = 300).

    Ablations train on the rest and compare on dev and validation; final models use all of train (per_template=0).
    """
    rows = load_split("train", data_dir)
    if per_template <= 0:
        return rows, []
    by_template = defaultdict(list)
    for r in rows:
        by_template[r["template"]].append(r["id"])
    rng = random.Random(seed)
    dev_ids = set()
    for t in sorted(by_template):
        ids = by_template[t][:]
        rng.shuffle(ids)
        dev_ids.update(ids[:per_template])
    return [r for r in rows if r["id"] not in dev_ids], [r for r in rows if r["id"] in dev_ids]


N_FOLDS = 5


def train_folds(n_folds: int = N_FOLDS, seed: int = 0, data_dir: Path = DATA_DIR) -> list[list[dict]]:
    """Train split into `n_folds` disjoint folds, stratified by template (5 x 60 per template by default).

    Out-of-fold evaluation trains on four folds and evaluates on the fifth, so every train question gets a held-out
    prediction: 1,800 held-out questions instead of the 300 in dev, for error rates per template and per step type.
    """
    rows = load_split("train", data_dir)
    by_template = defaultdict(list)
    for r in rows:
        by_template[r["template"]].append(r["id"])
    rng = random.Random(seed)
    fold_of = {}
    for t in sorted(by_template):
        ids = by_template[t][:]
        rng.shuffle(ids)
        for i, rid in enumerate(ids):
            fold_of[rid] = i % n_folds
    return [[r for r in rows if fold_of[r["id"]] == k] for k in range(n_folds)]


def load_rows(split: str, dev_per_template: int = 50, seed: int = 0) -> list[dict]:
    """train | validation | test, plus 'dev' (the train holdout), 'train_fit' (train minus dev),
    'foldK' (held-out fold K of 5) and 'train_nofoldK' (train minus fold K)."""
    m = re.fullmatch(r"(train_no)?fold(\d)", split)
    if m:
        folds = train_folds(seed=seed)
        k = int(m.group(2))
        return [r for i, f in enumerate(folds) if (i != k) == bool(m.group(1)) for r in f]
    if split == "dev":
        return train_dev_split(dev_per_template, seed)[1]
    if split == "train_fit":
        return train_dev_split(dev_per_template, seed)[0]
    return load_split(split)
