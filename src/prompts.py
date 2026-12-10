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
    # Every step small, for the measured failures of decomp: add or subtract a big number in two parts (no step carries
    # or borrows more than once), and multiply a round number by its tens digit, then by 10.
    "decomp3": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work one operation per line. To multiply by a two-digit number, split it into tens and ones, multiply "
            "each part, then add the parts. Add or subtract a large number in two steps: first the tens and "
            f"hundreds, then the ones. {FORMAT_LINE}\n\n"
            f"Example 1:\n{RULES_EXAMPLE}\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57 * 86 = 57 * 80 + 57 * 6 = 4560 + 342\n"
            "4560 + 342 = 4860 + 42 = 4902\n"
            "4902 - 48 = 4862 - 8 = 4854\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29 * 70 = 29 * 7 * 10 = 203 * 10 = 2030\n"
            "2030 - 64 = 1970 - 4 = 1966\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # decomp3, and the tens part of a product is also a one-digit product times 10 (longer: about 107 tokens).
    "decomp4": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work one operation per line. To multiply by a two-digit number, split it into tens and ones, multiply "
            "by the tens digit then by 10, multiply by the ones digit, then add the parts. Add or subtract a large "
            f"number in two steps: first the tens and hundreds, then the ones. {FORMAT_LINE}\n\n"
            f"Example 1:\n{RULES_EXAMPLE}\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57 * 86 = 57 * 8 * 10 + 57 * 6 = 456 * 10 + 342 = 4560 + 342\n"
            "4560 + 342 = 4860 + 42 = 4902\n"
            "4902 - 48 = 4862 - 8 = 4854\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29 * 70 = 29 * 7 * 10 = 203 * 10 = 2030\n"
            "2030 - 64 = 1970 - 4 = 1966\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # Scripted-trace procedure (scripts/make_traces.py): one-digit products, then big numbers added and subtracted in
    # two-digit chunks, last two digits first, so no step carries or borrows more than once.
    "chunk": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps. To multiply by a two-digit number, multiply by its tens digit and by its ones "
            "digit; the tens result times 10 plus the ones result is the product. Add or subtract large numbers in "
            "two-digit chunks: the last two digits first, then the rest, carrying or borrowing 1. "
            f"{FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57 * 8 = 456\n"
            "57 * 6 = 342\n"
            "4560 + 342: 60 + 42 = 102, 45 + 3 + 1 = 49\n"
            "4902 - 48: 102 - 48 = 54, 49 - 1 = 48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29 * 7 = 203\n"
            "2030 - 64: 130 - 64 = 66, 20 - 1 = 19\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # chunk without branches (scripts/make_traces.py chunk2): the first fold-0 test showed the model's errors in `chunk`
    # were the decisions (borrow or not, carry or not), not the arithmetic. Here the low chunk always has 3 digits,
    # subtraction always borrows, and the carry is always the first digit of the low result.
    "chunk2": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps. To multiply by a two-digit number, multiply by its tens digit and by its ones "
            "digit; the tens result times 10 plus the ones result is the product. Add or subtract large numbers in "
            "two-digit chunks: write the last two digits' result with 3 digits, then add its first digit to the rest. "
            "To subtract, always borrow 100 for the last two digits and take 1 from the rest. "
            f"{FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57 * 8 = 456\n"
            "57 * 6 = 342\n"
            "4560 + 342: 60 + 42 = 102, 45 + 3 + 1 = 49\n"
            "4902 - 48: 102 - 48 = 054, 49 - 1 + 0 = 48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29 * 7 = 203\n"
            "2030 - 64: 130 - 64 = 066, 20 - 1 + 0 = 19\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # chunk2 with one-digit products written out as tens part plus ones part (scripts/make_traces.py chunk3).
    "chunk3": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps. To multiply a two-digit number by one digit, multiply its tens and its ones, then "
            "add. To multiply by a two-digit number, multiply by its tens digit and by its ones digit; the tens "
            "result times 10 plus the ones result is the product. Add or subtract large numbers in two-digit chunks: "
            "write the last two digits' result with 3 digits, then add its first digit to the rest. To subtract, "
            f"always borrow 100 for the last two digits and take 1 from the rest. {FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 120 + 36 = 156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57 * 8 = 400 + 56 = 456\n"
            "57 * 6 = 300 + 42 = 342\n"
            "4560 + 342: 60 + 42 = 102, 45 + 3 + 1 = 49\n"
            "4902 - 48: 102 - 48 = 054, 49 - 1 + 0 = 48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29 * 7 = 140 + 63 = 203\n"
            "2030 - 64: 130 - 64 = 066, 20 - 1 + 0 = 19\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # chunk3 with no spaces inside the steps (a space before a digit costs a token): the control for chunk4.
    "chunk3ns": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps, without spaces. To multiply a two-digit number by one digit, multiply its tens and "
            "its ones, then add. To multiply by a two-digit number, multiply by its tens digit and by its ones digit; "
            "the tens result times 10 plus the ones result is the product. Add or subtract large numbers in two-digit "
            "chunks: write the last two digits' result with 3 digits, then add its first digit to the rest. To "
            f"subtract, always borrow 100 for the last two digits and take 1 from the rest. {FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43-17=26\n26*6=120+36=156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57*8=400+56=456\n"
            "57*6=300+42=342\n"
            "4560+342:60+42=102,45+3+1=49\n"
            "4902-48:102-48=054,49-1+0=48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29*7=140+63=203\n"
            "2030-64:130-64=066,20-1+0=19\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # chunk3ns, plus permission to correct a slip: training adds traces with one slipped value followed by ` redo`
    # and the step again (scripts/make_traces.py --aug retry; no loss on the slipped value).
    "chunk3nsr": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps, without spaces. To multiply a two-digit number by one digit, multiply its tens and "
            "its ones, then add. To multiply by a two-digit number, multiply by its tens digit and by its ones digit; "
            "the tens result times 10 plus the ones result is the product. Add or subtract large numbers in two-digit "
            "chunks: write the last two digits' result with 3 digits, then add its first digit to the rest. To "
            "subtract, always borrow 100 for the last two digits and take 1 from the rest. If a value you just wrote "
            f"is wrong, write ` redo` and that step again, then go on. {FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43-17=26\n26*6=120+36=156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57*8=400+56=456\n"
            "57*6=300+42=342\n"
            "4560+342:60+42=102,45+3+1=49\n"
            "4902-48:102-48=054,49-1+0=48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29*7=140+63=203\n"
            "2030-64:130-64=066,20-1+0=19\n"
            "FINAL: 1966"
        ),
        "user": "Problem: {expression}",
    },
    # chunk3ns, and before every sum whose first digit depends on a carry, the one-digit column that decides the
    # carry, written as two digits (scripts/make_traces.py chunk4; Dec 9 near-miss analysis).
    "chunk4": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps, without spaces. Before writing a sum, add the digits of the column that decides "
            "its carry and write that column sum with 2 digits. To multiply a two-digit number by one digit, "
            "multiply its tens and its ones, add the column where they overlap, then write the product. To multiply "
            "by a two-digit number, multiply by its tens digit and by its ones digit; the tens result times 10 plus "
            "the ones result is the product. Add or subtract large numbers in two-digit chunks: write the last two "
            "digits' result with 3 digits, then add its first digit to the rest. To subtract, always borrow 100 for "
            f"the last two digits and take 1 from the rest. {FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43-17=26\n26*6=120+36,2+3=05,156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57*8=400+56,0+5=05,456\n"
            "57*6=300+42,0+4=04,342\n"
            "4560+342:60+42=102,45+3+1,5+3+1=09,49\n"
            "4902-48:102-48=054,49-1+0=48\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29*7=140+63,4+6=10,203\n"
            "2030-64:130-64=066,20-1+0=19\n"
            "FINAL: 1966\n\n"
            "Example 4:\nProblem: 67 + 25\n67+25,7+5=12,92\nFINAL: 92"
        ),
        "user": "Problem: {expression}",
    },
    # Every sum or difference written ones digit first after `r`, then as the number (scripts/make_traces.py rev):
    # no step has to foresee a carry (Dec 9 night miss analysis).
    "rev": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps, without spaces. Write each sum or difference twice: first its digits in reverse "
            "order, ones digit first, after the letter r, then the number itself. To multiply a two-digit number by "
            "one digit, multiply its tens and its ones, then add. To multiply by a two-digit number, multiply by its "
            "tens digit and by its ones digit; the tens result times 10 plus the ones result is the product. "
            f"{FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43-17=r62=26\n26*6=120+36=r651=156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57*8=400+56=r654=456\n"
            "57*6=300+42=r243=342\n"
            "4560+342=r2094=4902\n"
            "4902-48=r4584=4854\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29*7=140+63=r302=203\n"
            "2030-64=r6691=1966\n"
            "FINAL: 1966\n\n"
            "Example 4:\nProblem: 67 + 25\n67+25=r29=92\nFINAL: 92"
        ),
        "user": "Problem: {expression}",
    },
    # rev with every carry and borrow written (scripts/make_traces.py rev(pairs=True)): after the letter c, one pair
    # per column, ones column first: the carry or borrow the column passes on, then its digit (Dec 10 analysis: the
    # rev models still wavered on chained carries and borrows, which rev leaves implicit).
    "revc": {
        "system": (
            f"You are a careful arithmetic solver. {ORDER_LINE} "
            "Work in small steps, without spaces. Write each sum or difference column by column, ones column first, "
            "after the letter c: for each column write two digits, the carry or borrow it passes to the next column "
            "and then its digit. Then write the number itself. To multiply a two-digit number by one digit, multiply "
            "its tens and its ones, then add. To multiply by a two-digit number, multiply by its tens digit and by "
            "its ones digit; the tens result times 10 plus the ones result is the product. "
            f"{FORMAT_LINE}\n\n"
            "Example 1:\nProblem: (43 - 17) * 6\n43-17=c1602=26\n26*6=120+36=c060501=156\nFINAL: 156\n\n"
            "Example 2:\nProblem: 57 * 86 - 48\n"
            "57*8=400+56=c060504=456\n"
            "57*6=300+42=c020403=342\n"
            "4560+342=c02100904=4902\n"
            "4902-48=c14150804=4854\n"
            "FINAL: 4854\n\n"
            "Example 3:\nProblem: 29 * 70 - 64\n"
            "29*7=140+63=c031002=203\n"
            "2030-64=c16161901=1966\n"
            "FINAL: 1966\n\n"
            "Example 4:\nProblem: 67 + 25\n67+25=c1209=92\nFINAL: 92"
        ),
        "user": "Problem: {expression}",
    },
}

# Expressions that appear in the worked examples above (checked against val/test in tests).
EXAMPLE_EXPRESSIONS = ("(43 - 17) * 6", "38 * 47 - 25", "57 * 86 - 48", "29 * 70 - 64", "67 + 25")


def messages(expression: str, prompt: str) -> list[dict[str, str]]:
    p = PROMPTS[prompt]
    return [
        {"role": "system", "content": p["system"]},
        {"role": "user", "content": p["user"].format(expression=expression)},
    ]


def render(tokenizer, expression: str, prompt: str) -> str:
    """The exact prompt string fed to the model, for training and inference alike."""
    return tokenizer.apply_chat_template(messages(expression, prompt), tokenize=False, add_generation_prompt=True)
