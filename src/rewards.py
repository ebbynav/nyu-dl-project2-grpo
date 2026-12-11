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


def make_trace_reward(weight: float = 0.6):
    """GATED (Dec 11): use only after the TA confirms it is allowed. A denser signal for wrong answers: 1.0 correct,
    0.0 unparseable (junk after FINAL stays punished), otherwise 0.1 + weight * (characters before the first divergence
    from the scripted reference trace of that TRAIN question / reference length). The reference comes from
    scripts/make_traces.py (the same traces as the SFT data, checked against the train labels); nothing at inference."""

    def trace_reward(completions, answer, reference, **kwargs) -> list[float]:
        out = []
        for c, a, ref in zip(completions, answer, reference):
            text = _text(c)
            pred = parse_strict(text)
            if pred is None:
                out.append(0.0)
            elif pred == int(a):
                out.append(1.0)
            else:
                ref, got = ref.strip(), text.strip()
                k = 0
                while k < min(len(ref), len(got)) and ref[k] == got[k]:
                    k += 1
                out.append(0.1 + weight * k / max(len(ref), 1))
        return out

    trace_reward.__name__ = "trace_reward"
    return trace_reward


def correct(completions, answer, **kwargs) -> list[float]:
    return [float(parse_strict(_text(c)) == int(a)) for c, a in zip(completions, answer)]


def get_reward_funcs(name: str, partial_weight: float = 0.3):
    """Returns (reward_funcs, reward_weights). `trace` needs a `reference` dataset column (src.grpo --reference)."""
    main = {"starter": starter_reward, "partial": make_partial_reward(partial_weight),
            "trace": make_trace_reward()}[name]
    return [main, correct], [1.0, 0.0]
