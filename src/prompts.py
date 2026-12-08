"""Fixed prompt templates. A run records the prompt name it was trained with, and inference uses exactly that one.

The rules require one fixed template for every question: it never depends on the row id or the difficulty.
The worked examples are fixed text (like the example in the competition rules), not computed per question.
"""
from __future__ import annotations

FORMAT_LINE = "Write the answer on a separate last line as `FINAL: <integer>`."
ORDER_LINE = (
    "Follow the order of operations: parentheses first, then multiplication, "
    "then addition and subtraction from left to right."
)
RULES_EXAMPLE = "Problem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"

PROMPTS: dict[str, dict[str, str]] = {
    # Minimal instruction, close to the starter description: no guidance on how to reason.
    "basic": {
        "system": "You are a helpful assistant.",
        "user": (
            "Solve the following arithmetic problem.\n{expression}\n"
            "End your response with a separate line containing FINAL: followed by the integer answer."
        ),
    },
    # One operation per line, with the example from the competition rules.
    "steps": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            f"Work one operation per line in the form `a op b = c`. {FORMAT_LINE}\n\n"
            f"Example:\n{RULES_EXAMPLE}"
        ),
        "user": "Problem: {expression}",
    },
    # Steps, plus splitting a two-digit multiplier into tens and ones.
    "decomp": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work one operation per line. To multiply by a two-digit number, split it into tens and ones, "
            f"multiply each part, then add the parts. {FORMAT_LINE}\n\n"
            f"Example 1:\n{RULES_EXAMPLE}\n\n"
            "Example 2:\nProblem: 38 * 47 - 25\n"
            "38 * 47 = 38 * 40 + 38 * 7 = 1520 + 266 = 1786\n"
            "1786 - 25 = 1761\nFINAL: 1761"
        ),
        "user": "Problem: {expression}",
    },
    # Decomp, and also split the two-digit number when multiplying by one digit.
    "decomp2": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work one operation per line. To multiply, split the larger number into tens and ones, "
            f"multiply each part, then add the parts. {FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n"
            "26 * 6 = 20 * 6 + 6 * 6 = 120 + 36 = 156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 38 * 47 - 25\n"
            "38 * 47 = 38 * 40 + 38 * 7 = 1520 + 266 = 1786\n"
            "1786 - 25 = 1761\nFINAL: 1761"
        ),
        "user": "Problem: {expression}",
    },
}

# Expressions that appear in the worked examples above (checked against val/test in tests).
EXAMPLE_EXPRESSIONS = ("(43 - 17) * 6", "38 * 47 - 25")


def messages(expression: str, prompt: str) -> list[dict[str, str]]:
    p = PROMPTS[prompt]
    return [
        {"role": "system", "content": p["system"]},
        {"role": "user", "content": p["user"].format(expression=expression)},
    ]


def render(tokenizer, expression: str, prompt: str) -> str:
    """The exact prompt string fed to the model, for training and inference alike."""
    return tokenizer.apply_chat_template(messages(expression, prompt), tokenize=False, add_generation_prompt=True)
