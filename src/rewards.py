"""GRPO reward functions. They compare the generated answer with the provided training label only
(the rules allow this); intermediate steps are not checked.

starter : 1.0 correct, 0.1 correctly formatted but wrong, 0.0 otherwise (the supplied baseline's reward).
partial : starter, plus up to `partial_weight` for a wrong but formatted answer close to the label
          (relative error), which gives a learning signal on questions where every sample in a group is wrong.
`correct` is logged as a metric with weight 0.
"""
from __future__ import annotations

from .parser import parse_strict


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    return completion[-1]["content"] if completion else ""  # conversational format


def starter_reward(completions, answer, **kwargs) -> list[float]:
    out = []
    for c, a in zip(completions, answer):
        pred = parse_strict(_text(c))
        out.append(1.0 if pred == int(a) else (0.1 if pred is not None else 0.0))
    return out


def make_partial_reward(partial_weight: float = 0.3, scale: float = 0.1):
    """Wrong answers earn 0.1 + partial_weight * max(0, 1 - |pred - a| / (scale * max(|a|, 10)))."""

    def partial_reward(completions, answer, **kwargs) -> list[float]:
        out = []
        for c, a in zip(completions, answer):
            a = int(a)
            pred = parse_strict(_text(c))
            if pred is None:
                out.append(0.0)
            elif pred == a:
                out.append(1.0)
            else:
                closeness = max(0.0, 1.0 - abs(pred - a) / (scale * max(abs(a), 10)))
                out.append(0.1 + partial_weight * closeness)
        return out

    partial_reward.__name__ = "partial_reward"
    return partial_reward


def correct(completions, answer, **kwargs) -> list[float]:
    return [float(parse_strict(_text(c)) == int(a)) for c, a in zip(completions, answer)]


def get_reward_funcs(name: str, partial_weight: float = 0.3):
    """Returns (reward_funcs, reward_weights)."""
    main = {"starter": starter_reward, "partial": make_partial_reward(partial_weight)}[name]
    return [main, correct], [1.0, 0.0]
